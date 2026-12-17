// Command vane-dictate is a local Apple Neural Engine (ANE) voice dictation
// daemon and CLI built on github.com/aurora-silicon/vane.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/niteria/vane-dictate/internal/audio"
	"github.com/niteria/vane-dictate/internal/daemon"
	"github.com/niteria/vane-dictate/internal/engine"
	"github.com/niteria/vane-dictate/internal/inject"
	"github.com/niteria/vane-dictate/internal/monitor"
	"github.com/niteria/vane-dictate/internal/sleep"
)

const (
	exitNotRunning = 3
	exitNoSpeech   = 4
)

func defaultModelPath() string {
	if v := os.Getenv("VANE_DICTATE_MODEL"); v != "" {
		return v
	}
	dataHome := os.Getenv("XDG_DATA_HOME")
	if dataHome == "" {
		if home, err := os.UserHomeDir(); err == nil {
			dataHome = filepath.Join(home, ".local", "share")
		}
	}
	if dataHome == "" {
		return ""
	}
	return filepath.Join(dataHome, "vane-dictate", "model")
}

func usage() {
	fmt.Fprintln(os.Stderr, `Usage: vane-dictate <command> [flags]

Commands:
  daemon    Run the background ANE dictation service
  start     Begin microphone recording (and warm ANE model concurrently)
  stop      Stop recording, transcribe on ANE, and paste (or --print)
  toggle    Start recording if idle, or stop & transcribe if recording
  cancel    Abort active recording without transcribing
  status        Show daemon and ANE model residency status (--json)
  unload        Immediately release the ANE model from device memory
  switch-model  Live-switch model bundle (cycles sibling models if no path given)
  watch         Stream live status updates (--waybar for Waybar JSON)
  monitor       Live TUI dashboard of ANE, GPU, CPU, and power counters`)
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(1)
	}
	cmd := os.Args[1]
	args := os.Args[2:]

	var code int
	switch cmd {
	case "daemon":
		code = runDaemon(args)
	case "start":
		code = runSimpleAction("start", args)
	case "stop":
		code = runStopOrToggle("stop", args)
	case "toggle":
		code = runStopOrToggle("toggle", args)
	case "cancel":
		code = runSimpleAction("cancel", args)
	case "unload":
		code = runSimpleAction("unload", args)
	case "switch-model":
		code = runSwitchModel(args)
	case "status":
		code = runStatus(args)
	case "watch":
		code = runWatch(args)
	case "monitor", "top":
		code = runMonitor(args)
	case "-h", "--help", "help":
		usage()
		code = 0
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", cmd)
		usage()
		code = 1
	}
	os.Exit(code)
}

func runDaemon(args []string) int {
	fs := flag.NewFlagSet("daemon", flag.ContinueOnError)
	modelPath := fs.String("model", defaultModelPath(), "Path to compiled vane STT bundle directory (Parakeet, Whisper, or Moonshine)")
	kind := fs.String("kind", "auto", "Model architecture: auto, parakeet, whisper, or moonshine")
	device := fs.String("device", "", "Explicit /dev/accel/accel* device path (empty auto-discovers)")
	inPlace := fs.Bool("in-place", true, "Use mmap in-place ANE surface execution")
	lang := fs.String("lang", "en", "Default Whisper language hint (ignored by Parakeet/Moonshine)")
	task := fs.String("task", "transcribe", "Default Whisper task: transcribe or translate")
	outputMode := fs.String("output", string(inject.ModeUniversal), "Text delivery mode: universal, wtype, clipboard, or none")
	preserveClip := fs.Bool("preserve-clipboard", true, "Save and restore previous UTF-8 clipboard in universal mode")
	preload := fs.Bool("preload", false, "Load the ANE model immediately at daemon startup instead of warming on first dictation")
	idleUnload := fs.Duration("idle-unload", 5*time.Minute, "Unload ANE chains after this idle duration (0 disables)")
	maxDur := fs.Duration("max-duration", 120*time.Second, "Maximum single recording duration")
	audioTarget := fs.String("audio-target", "", "Optional PipeWire audio input node target")
	pauseMedia := fs.Bool("pause-media", false, "Pause active MPRIS media players while recording")
	livePreview := fs.Bool("live-preview", true, "Run periodic ANE partial transcription while recording for live HUD preview")
	previewInterval := fs.Duration("preview-interval", 50*time.Millisecond, "Poll interval for event-driven live preview ANE passes")
	sockPath := fs.String("socket", daemon.DefaultSocketPath(), "Unix control socket path")
	statePath := fs.String("state-file", daemon.DefaultStatePath(), "Atomic JSON state file path")
	httpAddr := fs.String("http", "", "Optional OpenAI-compatible HTTP listen address (e.g. 127.0.0.1:8086)")
	apiKeyFile := fs.String("api-key-file", "", "Optional file containing Bearer token for HTTP API")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 1
	}
	if *modelPath == "" {
		fmt.Fprintln(os.Stderr, "error: --model (or VANE_DICTATE_MODEL) is required")
		return 1
	}

	var apiKey string
	if *apiKeyFile != "" {
		raw, err := os.ReadFile(*apiKeyFile)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: read --api-key-file: %v\n", err)
			return 1
		}
		apiKey = strings.TrimSpace(string(raw))
	}

	logger := log.New(os.Stderr, "vane-dictate: ", log.LstdFlags)
	loaderForPath := func(path string) (engine.Engine, error) {
		return engine.Open(path, engine.Options{
			Kind:    engine.Kind(*kind),
			Device:  *device,
			InPlace: *inPlace,
		})
	}
	loader := func() (engine.Engine, error) {
		return loaderForPath(*modelPath)
	}

	d, err := daemon.New(daemon.Config{
		SocketPath:      *sockPath,
		StatePath:       *statePath,
		HTTPAddr:        *httpAddr,
		APIKey:          apiKey,
		DefaultLang:     *lang,
		DefaultTask:     *task,
		Preload:         *preload,
		IdleUnload:      *idleUnload,
		PauseMedia:      *pauseMedia,
		LivePreview:     *livePreview,
		PreviewInterval: *previewInterval,
		ModelPath:       *modelPath,
		Loader:          loader,
		LoaderForPath:   loaderForPath,
		Recorder: audio.PipeWireRecorder{
			SampleRate:  16000,
			Target:      *audioTarget,
			MaxDuration: *maxDur,
		},
		Injector: inject.WaylandInjector{
			Mode:         inject.Mode(*outputMode),
			PreserveClip: *preserveClip,
		},
		Logger: logger,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return 1
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	// Unload ANE PreparedChains cleanly before deep sleep (s2r).
	go sleep.WatchPrepareForSleep(ctx, func() {
		logger.Printf("system suspending; unloading ANE model")
		_ = d.Cancel()
		if err := d.Unload(); err != nil {
			logger.Printf("sleep unload error: %v", err)
		}
	})

	logger.Printf("starting daemon (model=%s kind=%s output=%s idle_unload=%s socket=%s)",
		*modelPath, *kind, *outputMode, *idleUnload, *sockPath)
	if err := d.Serve(ctx); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return 1
	}
	return 0
}

func runSimpleAction(action string, args []string) int {
	fs := flag.NewFlagSet(action, flag.ContinueOnError)
	sockPath := fs.String("socket", daemon.DefaultSocketPath(), "Unix control socket path")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 1
	}
	resp, err := daemon.Send(*sockPath, daemon.RPCRequest{Action: action})
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return exitNotRunning
	}
	if !resp.OK {
		fmt.Fprintf(os.Stderr, "error: %s\n", resp.Error)
		return 1
	}
	return 0
}

func runStopOrToggle(action string, args []string) int {
	fs := flag.NewFlagSet(action, flag.ContinueOnError)
	sockPath := fs.String("socket", daemon.DefaultSocketPath(), "Unix control socket path")
	printOnly := fs.Bool("print", false, "Print transcript to stdout instead of pasting")
	lang := fs.String("lang", "", "Override Whisper language hint")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 1
	}
	resp, err := daemon.Send(*sockPath, daemon.RPCRequest{
		Action:    action,
		PrintOnly: *printOnly,
		Language:  *lang,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return exitNotRunning
	}
	if !resp.OK {
		fmt.Fprintf(os.Stderr, "error: %s\n", resp.Error)
		return 1
	}
	if *printOnly && resp.Action == "stop" {
		if resp.NoSpeech || resp.Text == "" {
			return exitNoSpeech
		}
		fmt.Print(resp.Text)
	}
	return 0
}

func runStatus(args []string) int {
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	sockPath := fs.String("socket", daemon.DefaultSocketPath(), "Unix control socket path")
	asJSON := fs.Bool("json", false, "Emit status as JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 1
	}
	resp, err := daemon.Send(*sockPath, daemon.RPCRequest{Action: "status"})
	if err != nil {
		if *asJSON {
			fmt.Println(`{"phase":"stopped","model_loaded":false}`)
		} else {
			fmt.Println("stopped")
		}
		return exitNotRunning
	}
	if *asJSON {
		raw, _ := json.Marshal(resp.State)
		fmt.Println(string(raw))
		return 0
	}
	loaded := "standby"
	if resp.State.ModelLoaded {
		loaded = "resident"
	} else if resp.State.ModelLoading {
		loaded = "loading"
	}
	fmt.Printf("%s (%s)\n", resp.State.Phase, loaded)
	return 0
}

func runWatch(args []string) int {
	fs := flag.NewFlagSet("watch", flag.ContinueOnError)
	sockPath := fs.String("socket", daemon.DefaultSocketPath(), "Unix control socket path")
	waybar := fs.Bool("waybar", true, "Emit Waybar custom module JSON lines")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 1
	}
	if err := daemon.Watch(*sockPath, *waybar, os.Stdout); err != nil {
		return 1
	}
	return 0
}

func runSwitchModel(args []string) int {
	fs := flag.NewFlagSet("switch-model", flag.ContinueOnError)
	sockPath := fs.String("socket", daemon.DefaultSocketPath(), "Unix control socket path")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 1
	}
	target := ""
	if fs.NArg() > 0 {
		target = fs.Arg(0)
	}
	resp, err := daemon.Send(*sockPath, daemon.RPCRequest{
		Action:    "switch_model",
		ModelPath: target,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return exitNotRunning
	}
	if !resp.OK {
		fmt.Fprintf(os.Stderr, "error: %s\n", resp.Error)
		return 1
	}
	name := resp.State.ModelName
	if name == "" {
		name = resp.State.ModelPath
	}
	fmt.Printf("switched to %s\n", name)
	return 0
}

func runMonitor(args []string) int {
	fs := flag.NewFlagSet("monitor", flag.ContinueOnError)
	sockPath := fs.String("socket", daemon.DefaultSocketPath(), "Unix control socket path")
	interval := fs.Duration("interval", 200*time.Millisecond, "Telemetry sampling interval")
	once := fs.Bool("once", false, "Render one snapshot frame and exit")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 1
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	if err := monitor.Run(ctx, monitor.Options{
		SocketPath: *sockPath,
		Interval:   *interval,
		Once:       *once,
	}); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return 1
	}
	return 0
}
