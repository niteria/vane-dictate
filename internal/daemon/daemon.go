package daemon

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/niteria/vane-dictate/internal/audio"
	"github.com/niteria/vane-dictate/internal/engine"
	"github.com/niteria/vane-dictate/internal/inject"
)

// Config configures a Daemon instance.
type Config struct {
	SocketPath      string
	StatePath       string
	HTTPAddr        string
	APIKey          string
	DefaultLang     string
	DefaultTask     string
	Preload         bool
	IdleUnload      time.Duration // 0 disables idle auto-unload
	PauseMedia      bool
	LivePreview     bool
	PreviewInterval time.Duration // default 650ms
	LevelInterval   time.Duration // default 60ms
	ModelPath       string
	Loader          engine.Loader
	LoaderForPath   func(path string) (engine.Engine, error)
	Recorder        audio.Recorder
	Injector        inject.Injector
	Logger          *log.Logger
}

// Daemon coordinates microphone recording, lazy/warm ANE model lifecycle,
// live streaming preview, Wayland text injection, Waybar state broadcasts,
// and optional HTTP transcription.
type Daemon struct {
	cfg Config
	log *log.Logger

	mu                  sync.Mutex
	phase               Phase
	lastErr             string
	partialText         string
	audioLevel          float32
	elapsedS            float64
	previewLockedOffset int
	previewLockedText   string
	previewLastSamples  int
	previewLastText     string
	recSess             audio.Session
	recCancel           context.CancelFunc
	recWG               sync.WaitGroup
	mediaPauser         audio.MediaPauser
	transcribing        bool
	subscribers         map[chan StateSnapshot]struct{}
	idleTimer           *time.Timer
	idleGen             uint64
	closed              bool

	// Engine lifecycle (protected by engMu; transcribeMu serializes ANE execution).
	engMu        sync.Mutex
	transcribeMu sync.Mutex
	eng          engine.Engine
	modelPath    string
	modelName    string
	modelKind    string
	residency    string
	loading      bool
	loadDone     chan struct{}
	loadErr      error
}

// ModelOption describes an installed compiled model bundle on disk.
type ModelOption struct {
	Path      string
	ModelName string
	Label     string
}

// DiscoverModels scans the parent directory of activePath for compiled model
// bundles containing manifest.json, deduplicating symlinks.
func DiscoverModels(activePath string) []ModelOption {
	if activePath == "" {
		return nil
	}
	baseDir := filepath.Dir(activePath)
	entries, err := os.ReadDir(baseDir)
	if err != nil {
		return nil
	}
	seen := make(map[string]struct{})
	var opts []ModelOption
	addCandidate := func(p string) {
		resolved := p
		if r, err := filepath.EvalSymlinks(p); err == nil {
			resolved = r
		}
		if _, ok := seen[resolved]; ok {
			return
		}
		manifestPath := filepath.Join(resolved, "manifest.json")
		if _, err := os.Stat(manifestPath); err != nil {
			return
		}
		seen[resolved] = struct{}{}
		name := readModelNameFromManifest(resolved)
		label := filepath.Base(resolved)
		if name != "" {
			label = name
		}
		opts = append(opts, ModelOption{
			Path:      resolved,
			ModelName: name,
			Label:     label,
		})
	}
	for _, e := range entries {
		addCandidate(filepath.Join(baseDir, e.Name()))
	}
	addCandidate(activePath)
	sort.Slice(opts, func(i, j int) bool { return opts[i].Path < opts[j].Path })
	return opts
}

func readModelNameFromManifest(dir string) string {
	if dir == "" {
		return ""
	}
	raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return ""
	}
	var m struct {
		ModelName string `json:"model_name"`
	}
	if err := json.Unmarshal(raw, &m); err != nil {
		return ""
	}
	return strings.TrimSpace(m.ModelName)
}

// New constructs a Daemon from cfg.
func New(cfg Config) (*Daemon, error) {
	if cfg.Loader == nil && cfg.LoaderForPath == nil {
		return nil, errors.New("daemon requires engine.Loader or LoaderForPath")
	}
	if cfg.Recorder == nil {
		cfg.Recorder = audio.PipeWireRecorder{}
	}
	if cfg.Injector == nil {
		cfg.Injector = inject.WaylandInjector{Mode: inject.ModeUniversal, PreserveClip: true}
	}
	if cfg.SocketPath == "" {
		cfg.SocketPath = DefaultSocketPath()
	}
	if cfg.StatePath == "" {
		cfg.StatePath = DefaultStatePath()
	}
	if cfg.PreviewInterval <= 0 {
		cfg.PreviewInterval = 50 * time.Millisecond
	}
	if cfg.LevelInterval <= 0 {
		cfg.LevelInterval = 33 * time.Millisecond
	}
	logger := cfg.Logger
	if logger == nil {
		logger = log.New(os.Stderr, "vane-dictate: ", log.LstdFlags)
	}
	resolvedPath := cfg.ModelPath
	if resolvedPath != "" {
		if r, err := filepath.EvalSymlinks(resolvedPath); err == nil {
			resolvedPath = r
		}
	}
	return &Daemon{
		cfg:         cfg,
		log:         logger,
		phase:       PhaseIdle,
		modelPath:   resolvedPath,
		modelName:   readModelNameFromManifest(resolvedPath),
		mediaPauser: audio.MediaPauser{Enabled: cfg.PauseMedia},
		subscribers: make(map[chan StateSnapshot]struct{}),
	}, nil
}

// State returns a snapshot of the daemon's current state.
func (d *Daemon) State() StateSnapshot {
	d.mu.Lock()
	phase := d.phase
	lastErr := d.lastErr
	partial := d.partialText
	level := d.audioLevel
	elapsed := d.elapsedS
	d.mu.Unlock()

	d.engMu.Lock()
	loaded := d.eng != nil
	loading := d.loading
	name := d.modelName
	modelPath := d.modelPath
	kind := d.modelKind
	residency := d.residency
	d.engMu.Unlock()

	return StateSnapshot{
		Phase:         phase,
		ModelLoaded:   loaded,
		ModelLoading:  loading,
		ModelName:     name,
		ModelPath:     modelPath,
		ModelKind:     kind,
		ResidencyMode: residency,
		PartialText:   partial,
		AudioLevel:    level,
		ElapsedS:      elapsed,
		LastError:     lastErr,
	}
}

func (d *Daemon) fanout(snap StateSnapshot) {
	d.mu.Lock()
	for ch := range d.subscribers {
		select {
		case ch <- snap:
		default:
			select {
			case <-ch:
			default:
			}
			select {
			case ch <- snap:
			default:
			}
		}
	}
	d.mu.Unlock()
}

// broadcast writes state.json atomically and pushes to all watch subscribers.
func (d *Daemon) broadcast() {
	snap := d.State()
	d.writeStateFile(snap)
	d.fanout(snap)
}

// broadcastLive pushes high-frequency audio level/timer updates to watch
// subscribers without touching state.json on disk.
func (d *Daemon) broadcastLive() {
	d.fanout(d.State())
}

func (d *Daemon) writeStateFile(snap StateSnapshot) {
	if d.cfg.StatePath == "" {
		return
	}
	dir := filepath.Dir(d.cfg.StatePath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return
	}
	raw, err := json.Marshal(snap)
	if err != nil {
		return
	}
	raw = append(raw, '\n')
	tmp := d.cfg.StatePath + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err == nil {
		_ = os.Rename(tmp, d.cfg.StatePath)
	}
}

func (d *Daemon) subscribe() (chan StateSnapshot, func()) {
	ch := make(chan StateSnapshot, 16)
	d.mu.Lock()
	d.subscribers[ch] = struct{}{}
	d.mu.Unlock()
	ch <- d.State()
	return ch, func() {
		d.mu.Lock()
		delete(d.subscribers, ch)
		d.mu.Unlock()
	}
}

// startWarmup begins loading the ANE engine in the background if it is not yet
// loaded or currently loading. Safe to call concurrently.
func (d *Daemon) startWarmup() {
	d.engMu.Lock()
	if d.eng != nil || d.loading {
		d.engMu.Unlock()
		return
	}
	d.loading = true
	d.loadErr = nil
	done := make(chan struct{})
	d.loadDone = done
	d.engMu.Unlock()

	d.broadcast()

	go func() {
		t0 := time.Now()
		d.engMu.Lock()
		loadPath := d.modelPath
		d.engMu.Unlock()
		var (
			eng engine.Engine
			err error
		)
		if d.cfg.LoaderForPath != nil && loadPath != "" {
			eng, err = d.cfg.LoaderForPath(loadPath)
		} else {
			eng, err = d.cfg.Loader()
		}
		d.engMu.Lock()
		d.loading = false
		if err != nil {
			d.loadErr = err
		} else {
			d.eng = eng
			d.modelName = eng.ModelName()
			d.modelKind = string(eng.Kind())
			if rr, ok := eng.(interface{ ResidencyMode() string }); ok {
				d.residency = rr.ResidencyMode()
			}
			if d.residency != "" {
				d.log.Printf("loaded ANE model %s (%s, %s) in %s", d.modelName, d.modelKind, d.residency, time.Since(t0).Round(time.Millisecond))
			} else {
				d.log.Printf("loaded ANE model %s (%s) in %s", d.modelName, d.modelKind, time.Since(t0).Round(time.Millisecond))
			}
		}
		close(done)
		d.engMu.Unlock()

		d.broadcast()
		if err == nil {
			d.resetIdleTimer()
		}
	}()
}

// ensureEngine waits for any in-flight warmup (or triggers one) and returns the loaded Engine.
func (d *Daemon) ensureEngine() (engine.Engine, error) {
	d.engMu.Lock()
	if d.eng != nil {
		eng := d.eng
		d.engMu.Unlock()
		return eng, nil
	}
	if !d.loading {
		d.engMu.Unlock()
		d.startWarmup()
		d.engMu.Lock()
	}
	done := d.loadDone
	d.engMu.Unlock()

	if done != nil {
		<-done
	}

	d.engMu.Lock()
	defer d.engMu.Unlock()
	if d.eng != nil {
		return d.eng, nil
	}
	if d.loadErr != nil {
		return nil, d.loadErr
	}
	return nil, errors.New("ANE engine failed to load")
}

// Unload closes the resident ANE engine (releasing all /dev/accel/accel0 FDs
// and pinned DMA surfaces). Safe to call on idle timeout or before deep sleep.
func (d *Daemon) Unload() error {
	d.transcribeMu.Lock()
	defer d.transcribeMu.Unlock()

	d.engMu.Lock()
	done := d.loadDone
	loading := d.loading
	d.engMu.Unlock()
	if loading && done != nil {
		<-done
	}

	d.mu.Lock()
	if d.idleTimer != nil {
		d.idleTimer.Stop()
		d.idleTimer = nil
	}
	if d.phase == PhaseRecording {
		d.mu.Unlock()
		return nil
	}
	d.mu.Unlock()

	d.engMu.Lock()
	eng := d.eng
	d.eng = nil
	d.residency = ""
	d.engMu.Unlock()

	if eng == nil {
		return nil
	}
	err := eng.Close()
	d.log.Printf("unloaded ANE model (released device memory)")
	d.broadcast()
	return err
}

// SwitchModel swaps the active compiled model bundle live without restarting
// the daemon. When targetPath is empty, it cycles to the next sibling model
// bundle in the active model's parent directory.
func (d *Daemon) SwitchModel(targetPath string) error {
	if d.cfg.LoaderForPath == nil {
		return errors.New("daemon does not support dynamic model switching")
	}

	d.transcribeMu.Lock()
	defer d.transcribeMu.Unlock()

	d.engMu.Lock()
	done := d.loadDone
	loading := d.loading
	curPath := d.modelPath
	d.engMu.Unlock()
	if loading && done != nil {
		<-done
	}

	d.mu.Lock()
	if d.phase == PhaseRecording || d.transcribing {
		d.mu.Unlock()
		return errors.New("cannot switch model while recording or transcribing")
	}
	if d.idleTimer != nil {
		d.idleTimer.Stop()
		d.idleTimer = nil
	}
	d.mu.Unlock()

	if targetPath == "" {
		opts := DiscoverModels(curPath)
		if len(opts) < 2 {
			return fmt.Errorf("need at least 2 installed model bundles in %s to cycle", filepath.Dir(curPath))
		}
		nextIdx := 0
		for i, opt := range opts {
			if opt.Path == curPath {
				nextIdx = (i + 1) % len(opts)
				break
			}
		}
		targetPath = opts[nextIdx].Path
	}

	resolved := targetPath
	if r, err := filepath.EvalSymlinks(targetPath); err == nil {
		resolved = r
	}
	if _, err := os.Stat(filepath.Join(resolved, "manifest.json")); err != nil {
		return fmt.Errorf("model %q missing manifest.json: %w", targetPath, err)
	}
	if resolved == curPath {
		return nil
	}

	d.engMu.Lock()
	eng := d.eng
	wasLoaded := eng != nil
	d.eng = nil
	d.residency = ""
	d.modelPath = resolved
	d.modelName = readModelNameFromManifest(resolved)
	d.modelKind = ""
	d.engMu.Unlock()

	if eng != nil {
		_ = eng.Close()
	}

	// If the daemon's configured --model path is a symlink in the same directory
	// (e.g. ~/.local/share/vane-dictate/model -> model-v2), keep the symlink in
	// sync so the selected model persists across daemon restarts.
	if d.cfg.ModelPath != "" {
		if fi, err := os.Lstat(d.cfg.ModelPath); err == nil && fi.Mode()&os.ModeSymlink != 0 {
			if filepath.Dir(d.cfg.ModelPath) == filepath.Dir(resolved) {
				tmpLink := d.cfg.ModelPath + ".switch.tmp"
				_ = os.Remove(tmpLink)
				if err := os.Symlink(filepath.Base(resolved), tmpLink); err == nil {
					_ = os.Rename(tmpLink, d.cfg.ModelPath)
				}
			}
		}
	}

	d.log.Printf("switched ANE model to %s (%s)", d.modelName, resolved)
	d.broadcast()
	if wasLoaded {
		d.startWarmup()
	}
	return nil
}

func (d *Daemon) resetIdleTimer() {
	if d.cfg.IdleUnload <= 0 {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return
	}
	if d.idleTimer != nil {
		d.idleTimer.Stop()
	}
	d.idleGen++
	gen := d.idleGen
	d.idleTimer = time.AfterFunc(d.cfg.IdleUnload, func() {
		d.mu.Lock()
		if d.closed || d.idleGen != gen || d.phase != PhaseIdle || d.transcribing {
			d.mu.Unlock()
			return
		}
		d.mu.Unlock()
		_ = d.Unload()
	})
}

func (d *Daemon) runLevelLoop(ctx context.Context, sess audio.Session) {
	ticker := time.NewTicker(d.cfg.LevelInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			_, lvl, elapsed := sess.Metrics()
			d.mu.Lock()
			if d.phase != PhaseRecording {
				d.mu.Unlock()
				return
			}
			d.audioLevel = lvl
			d.elapsedS = elapsed.Seconds()
			d.mu.Unlock()
			d.broadcastLive()
		}
	}
}

func hasSpeechEnergy(samples []float32) bool {
	// Keep this threshold far below quiet raw laptop MEMS mics (~0.001-0.01)
	// so only true digital silence is skipped.
	return engine.PeakAmplitude(samples) >= 0.00015
}

func (d *Daemon) runPreviewLoop(ctx context.Context, sess audio.Session) {
	// Wait until the ANE engine is loaded (or recording ends early).
	loadCh := make(chan engine.Engine, 1)
	go func() {
		if eng, err := d.ensureEngine(); err == nil {
			loadCh <- eng
		} else {
			loadCh <- nil
		}
	}()

	var eng engine.Engine
	select {
	case <-ctx.Done():
		return
	case eng = <-loadCh:
		if eng == nil {
			return
		}
	}

	sr := eng.SampleRate()
	if sr <= 0 {
		sr = 16000
	}
	// Fire the first preview as soon as ~160ms of speech arrives, then run
	// back-to-back whenever >=64ms of new audio arrives (driven immediately
	// by PipeWire read events rather than waiting on a polling ticker).
	minInitialSamples := (sr * 160) / 1000
	minStepSamples := (sr * 64) / 1000
	maxBucket := eng.MaxBucketSamples()
	overlap := engine.OverlapSamples(sr, maxBucket)
	minStepBucket := maxBucket / 2
	if minStepBucket < 1 {
		minStepBucket = 1
	}
	lastSampleCount := 0
	lockedOffset := 0
	lockedText := ""

	var notifyCh <-chan struct{}
	var ticker *time.Ticker
	var tickCh <-chan time.Time
	if ns, ok := sess.(audio.NotifyingSession); ok {
		notifyCh = ns.Notify()
	} else {
		ticker = time.NewTicker(d.cfg.PreviewInterval)
		defer ticker.Stop()
		tickCh = ticker.C
	}

	for {
		select {
		case <-ctx.Done():
			return
		case <-notifyCh:
		case <-tickCh:
		}

		n, _, _ := sess.Metrics()
		if n < minInitialSamples || n-lastSampleCount < minStepSamples {
			continue
		}

		samples := sess.Snapshot()
		if ctx.Err() != nil || len(samples) <= lockedOffset {
			continue
		}

		// Skip redundant ANE passes only if the newly arrived tail is near-digital
		// silence, and never mark skipped audio as transcribed for Stop() reuse.
		if lastSampleCount > 0 && lastSampleCount <= len(samples) && !hasSpeechEnergy(samples[lastSampleCount:]) {
			lastSampleCount = len(samples)
			continue
		}

		// If the active tail exceeds one ANE bucket, lock completed windows with
		// quiet-valley splits + audio overlap + word-level deduplication so live
		// preview stays a single fast ANE bucket with zero dropped boundary words.
		tail := samples[lockedOffset:]
		if maxBucket > 0 && len(tail) > maxBucket {
			for len(tail) > maxBucket {
				if ctx.Err() != nil {
					return
				}
				splitRel := engine.FindQuietSplit(tail[:maxBucket], sr, maxBucket)
				winSamples := tail[:splitRel]

				d.transcribeMu.Lock()
				if ctx.Err() != nil {
					d.transcribeMu.Unlock()
					return
				}
				res, err := eng.TranscribeBucket(engine.NormalizeQuietSpeech(winSamples), engine.Request{
					Language: d.cfg.DefaultLang,
					Task:     d.cfg.DefaultTask,
				})
				d.transcribeMu.Unlock()
				if err != nil {
					return
				}
				if txt := strings.TrimSpace(res.Text); txt != "" {
					lockedText = engine.StitchOverlappedText(lockedText, txt)
				}
				advance := splitRel - overlap
				if advance < minStepBucket {
					advance = minStepBucket
				}
				lockedOffset += advance
				tail = samples[lockedOffset:]
			}
		}

		if ctx.Err() != nil {
			return
		}
		d.transcribeMu.Lock()
		if ctx.Err() != nil {
			d.transcribeMu.Unlock()
			return
		}
		res, err := eng.TranscribeBucket(engine.NormalizeQuietSpeech(tail), engine.Request{
			Language: d.cfg.DefaultLang,
			Task:     d.cfg.DefaultTask,
		})
		d.transcribeMu.Unlock()
		if err != nil || ctx.Err() != nil {
			continue
		}

		lastSampleCount = len(samples)
		combined := engine.StitchOverlappedText(lockedText, strings.TrimSpace(res.Text))

		d.mu.Lock()
		if d.phase == PhaseRecording {
			changed := d.partialText != combined
			d.partialText = combined
			d.previewLockedOffset = lockedOffset
			d.previewLockedText = lockedText
			d.previewLastSamples = len(samples)
			d.previewLastText = combined
			if res.ResidencyMode != "" {
				d.engMu.Lock()
				d.residency = res.ResidencyMode
				d.engMu.Unlock()
			}
			d.mu.Unlock()
			if changed {
				d.broadcast()
			}
		} else {
			d.mu.Unlock()
		}
	}
}

// Start begins microphone capture, warms the ANE model concurrently, and starts
// live mic level + streaming preview loops.
func (d *Daemon) Start(ctx context.Context) (RPCResponse, error) {
	d.mu.Lock()
	if d.phase == PhaseRecording {
		d.mu.Unlock()
		return RPCResponse{OK: true, Action: "start", State: d.State()}, nil
	}
	if d.phase == PhaseTranscribing {
		d.mu.Unlock()
		return RPCResponse{OK: false, Action: "start", Error: "transcription in progress", State: d.State()}, errors.New("transcription in progress")
	}
	if d.idleTimer != nil {
		d.idleTimer.Stop()
	}
	d.mediaPauser.Pause()
	sess, err := d.cfg.Recorder.Start(ctx)
	if err != nil {
		d.mediaPauser.Resume()
		d.phase = PhaseError
		d.lastErr = err.Error()
		d.mu.Unlock()
		d.broadcast()
		return RPCResponse{OK: false, Action: "start", Error: err.Error(), State: d.State()}, err
	}
	recCtx, recCancel := context.WithCancel(ctx)
	d.recSess = sess
	d.recCancel = recCancel
	d.phase = PhaseRecording
	d.partialText = ""
	d.audioLevel = 0
	d.elapsedS = 0
	d.previewLockedOffset = 0
	d.previewLockedText = ""
	d.previewLastSamples = 0
	d.previewLastText = ""
	d.lastErr = ""
	d.recWG.Add(1)
	go func() {
		defer d.recWG.Done()
		d.runLevelLoop(recCtx, sess)
	}()
	if d.cfg.LivePreview {
		d.recWG.Add(1)
		go func() {
			defer d.recWG.Done()
			d.runPreviewLoop(recCtx, sess)
		}()
	}
	d.mu.Unlock()

	// Warm ANE chains concurrently while the user speaks.
	d.startWarmup()
	d.broadcast()
	return RPCResponse{OK: true, Action: "start", State: d.State()}, nil
}

// Stop ends recording, runs the final exact ANE transcription, and optionally
// injects the text.
func (d *Daemon) Stop(req RPCRequest) (RPCResponse, error) {
	d.mu.Lock()
	if d.phase != PhaseRecording || d.recSess == nil {
		d.mu.Unlock()
		return RPCResponse{OK: true, Action: "stop", NoSpeech: true, State: d.State()}, nil
	}
	sess := d.recSess
	recCancel := d.recCancel
	d.recSess = nil
	d.recCancel = nil
	d.phase = PhaseTranscribing
	d.audioLevel = 0
	d.transcribing = true
	d.mu.Unlock()

	if recCancel != nil {
		recCancel()
	}
	d.broadcast()

	samples, stopErr := sess.Stop()
	d.mediaPauser.Resume()
	d.recWG.Wait()

	if stopErr != nil {
		d.finishWithError(stopErr)
		return RPCResponse{OK: false, Action: "stop", Error: stopErr.Error(), State: d.State()}, stopErr
	}

	lang := req.Language
	if lang == "" {
		lang = d.cfg.DefaultLang
	}

	d.mu.Lock()
	lockedOffset := d.previewLockedOffset
	lockedText := d.previewLockedText
	lastSamples := d.previewLastSamples
	lastText := d.previewLastText
	d.mu.Unlock()

	var (
		text      string
		totalMS   float64
		audioSecs float64
	)
	// Reuse the last preview result when no new speech arrived since that exact
	// ANE pass (zero new samples, or <=20ms of digital silence); otherwise run
	// one crisp final pass on the active tail so ending syllables are never clipped.
	canReuse := lang == d.cfg.DefaultLang && lastSamples > 0 && lastSamples <= len(samples) &&
		(lastSamples == len(samples) || (len(samples)-lastSamples <= 320 && !hasSpeechEnergy(samples[lastSamples:])))

	if canReuse {
		text = strings.TrimSpace(lastText)
		audioSecs = float64(len(samples)) / 16000.0
	} else {
		tail := samples
		prefix := ""
		if lang == d.cfg.DefaultLang && lockedOffset > 0 && lockedOffset <= len(samples) {
			tail = samples[lockedOffset:]
			prefix = lockedText
		}
		res, err := d.TranscribeSamples(tail, engine.Request{
			Language: lang,
			Task:     d.cfg.DefaultTask,
		})
		if err != nil {
			d.finishWithError(err)
			return RPCResponse{OK: false, Action: "stop", Error: err.Error(), State: d.State()}, err
		}
		text = engine.StitchOverlappedText(prefix, strings.TrimSpace(res.Text))
		totalMS = res.TotalMS
		audioSecs = float64(len(samples)) / 16000.0
	}
	d.log.Printf("transcribed %.2fs audio in %.0fms (peak=%.5f, chars=%d, reused=%v)",
		audioSecs, totalMS, engine.PeakAmplitude(samples), len(text), canReuse)

	if text != "" && !req.PrintOnly {
		if injErr := d.cfg.Injector.Inject(text); injErr != nil {
			d.log.Printf("inject error: %v", injErr)
		}
	}

	d.mu.Lock()
	d.phase = PhaseIdle
	d.partialText = ""
	d.audioLevel = 0
	d.elapsedS = 0
	d.previewLockedOffset = 0
	d.previewLockedText = ""
	d.previewLastSamples = 0
	d.previewLastText = ""
	d.lastErr = ""
	d.transcribing = false
	d.mu.Unlock()

	d.broadcast()
	d.resetIdleTimer()

	return RPCResponse{
		OK:        true,
		Action:    "stop",
		Text:      text,
		NoSpeech:  text == "",
		TotalMS:   totalMS,
		AudioSecs: audioSecs,
		State:     d.State(),
	}, nil
}

// Cancel aborts an active recording without transcribing.
func (d *Daemon) Cancel() RPCResponse {
	d.mu.Lock()
	sess := d.recSess
	recCancel := d.recCancel
	d.recSess = nil
	d.recCancel = nil
	if d.phase == PhaseRecording {
		d.phase = PhaseIdle
		d.partialText = ""
		d.audioLevel = 0
		d.elapsedS = 0
	}
	d.mu.Unlock()

	if recCancel != nil {
		recCancel()
	}
	if sess != nil {
		_ = sess.Cancel()
		d.mediaPauser.Resume()
		d.recWG.Wait()
		d.broadcast()
		d.resetIdleTimer()
	}
	return RPCResponse{OK: true, Action: "cancel", State: d.State()}
}

// Toggle starts recording if idle, or stops and transcribes if recording.
func (d *Daemon) Toggle(ctx context.Context, req RPCRequest) (RPCResponse, error) {
	d.mu.Lock()
	isRec := d.phase == PhaseRecording
	d.mu.Unlock()
	if isRec {
		return d.Stop(req)
	}
	return d.Start(ctx)
}

// TranscribeSamples runs 16 kHz mono float32 samples through the daemon's managed
// ANE engine (serialized across dictation and HTTP requests).
func (d *Daemon) TranscribeSamples(samples []float32, req engine.Request) (engine.Result, error) {
	d.transcribeMu.Lock()
	defer d.transcribeMu.Unlock()

	eng, err := d.ensureEngine()
	if err != nil {
		return engine.Result{}, err
	}
	res, err := engine.Transcribe(eng, samples, req)
	if err != nil {
		return engine.Result{}, err
	}
	if res.ResidencyMode != "" {
		d.engMu.Lock()
		d.residency = res.ResidencyMode
		d.engMu.Unlock()
	}
	d.resetIdleTimer()
	return res, nil
}

func (d *Daemon) finishWithError(err error) {
	d.mu.Lock()
	d.phase = PhaseError
	d.lastErr = err.Error()
	d.partialText = ""
	d.audioLevel = 0
	d.elapsedS = 0
	d.transcribing = false
	d.mu.Unlock()
	d.broadcast()
	d.resetIdleTimer()
}

// Serve runs the Unix control socket server (and optional HTTP server) until ctx
// is cancelled, cleanly releasing ANE resources on exit.
func (d *Daemon) Serve(ctx context.Context) error {
	sockDir := filepath.Dir(d.cfg.SocketPath)
	if err := os.MkdirAll(sockDir, 0o700); err != nil {
		return fmt.Errorf("create socket dir: %w", err)
	}
	_ = os.Remove(d.cfg.SocketPath)

	ln, err := net.Listen("unix", d.cfg.SocketPath)
	if err != nil {
		return fmt.Errorf("listen unix %q: %w", d.cfg.SocketPath, err)
	}
	_ = os.Chmod(d.cfg.SocketPath, 0o600)

	defer func() {
		d.mu.Lock()
		d.closed = true
		if d.idleTimer != nil {
			d.idleTimer.Stop()
		}
		sess := d.recSess
		recCancel := d.recCancel
		d.recSess = nil
		d.recCancel = nil
		d.mu.Unlock()
		if recCancel != nil {
			recCancel()
		}
		if sess != nil {
			_ = sess.Cancel()
			d.mediaPauser.Resume()
		}
		d.recWG.Wait()
		_ = d.Unload()
		_ = ln.Close()
		_ = os.Remove(d.cfg.SocketPath)
	}()

	d.broadcast()
	if d.cfg.Preload {
		d.startWarmup()
	}

	var httpErrCh chan error
	if d.cfg.HTTPAddr != "" {
		httpErrCh = make(chan error, 1)
		go func() {
			httpErrCh <- d.serveHTTP(ctx)
		}()
	}

	go func() {
		<-ctx.Done()
		_ = ln.Close()
	}()

	for {
		conn, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil {
				if httpErrCh != nil {
					<-httpErrCh
				}
				return nil
			}
			return fmt.Errorf("accept unix socket: %w", err)
		}
		go d.handleConn(ctx, conn)
	}
}

func (d *Daemon) handleConn(ctx context.Context, conn net.Conn) {
	defer conn.Close()
	sc := bufio.NewScanner(conn)
	sc.Buffer(make([]byte, 4096), 64*1024)
	if !sc.Scan() {
		return
	}
	var req RPCRequest
	if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
		_ = writeJSONLine(conn, RPCResponse{OK: false, Error: fmt.Sprintf("invalid json: %v", err), State: d.State()})
		return
	}

	switch req.Action {
	case "start":
		resp, _ := d.Start(ctx)
		_ = writeJSONLine(conn, resp)
	case "stop":
		resp, _ := d.Stop(req)
		_ = writeJSONLine(conn, resp)
	case "toggle":
		resp, _ := d.Toggle(ctx, req)
		_ = writeJSONLine(conn, resp)
	case "cancel":
		_ = writeJSONLine(conn, d.Cancel())
	case "status":
		_ = writeJSONLine(conn, RPCResponse{OK: true, Action: "status", State: d.State()})
	case "unload":
		err := d.Unload()
		resp := RPCResponse{OK: err == nil, Action: "unload", State: d.State()}
		if err != nil {
			resp.Error = err.Error()
		}
		_ = writeJSONLine(conn, resp)
	case "switch_model":
		err := d.SwitchModel(req.ModelPath)
		resp := RPCResponse{OK: err == nil, Action: "switch_model", State: d.State()}
		if err != nil {
			resp.Error = err.Error()
		}
		_ = writeJSONLine(conn, resp)
	case "watch":
		d.handleWatch(ctx, conn, req.Waybar)
	default:
		_ = writeJSONLine(conn, RPCResponse{OK: false, Error: fmt.Sprintf("unknown action %q", req.Action), State: d.State()})
	}
}

func (d *Daemon) handleWatch(ctx context.Context, conn net.Conn, waybar bool) {
	ch, unsub := d.subscribe()
	defer unsub()

	for {
		select {
		case <-ctx.Done():
			return
		case snap := <-ch:
			var err error
			if waybar {
				err = writeJSONLine(conn, snap.ToWaybar())
			} else {
				err = writeJSONLine(conn, snap)
			}
			if err != nil {
				return
			}
		}
	}
}

func writeJSONLine(conn net.Conn, v any) error {
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	_, err = conn.Write(raw)
	return err
}
