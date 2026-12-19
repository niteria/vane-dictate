package monitor

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/niteria/vane-dictate/internal/daemon"
)

func TestParsers(t *testing.T) {
	ane := ParseANEStats("busy_ns 229936189736\njobs 68781\n")
	if !ane.Available || ane.BusyNS != 229936189736 || ane.Jobs != 68781 {
		t.Fatalf("unexpected ane stats: %+v", ane)
	}

	gpu := ParseAGXStats("pstate 2\nachieved_frequency_hz 492000000\nbusy_ns 1457125350\n")
	if !gpu.Available || gpu.BusyNS != 1457125350 || gpu.FreqHz != 492000000 || gpu.FreqStale {
		t.Fatalf("unexpected gpu stats: %+v", gpu)
	}
	gpuStale := ParseAGXStats("pstate stale\nachieved_frequency_hz stale\nbusy_ns 1457125350\n")
	if !gpuStale.Available || !gpuStale.FreqStale {
		t.Fatalf("unexpected stale gpu stats: %+v", gpuStale)
	}

	total, cores := ParseProcStat("cpu  100 0 50 850 0 0 0 0 0 0\ncpu0 50 0 25 425 0 0 0 0 0 0\ncpu1 50 0 25 425 0 0 0 0 0 0\nintr 123\n")
	if total.Total != 1000 || total.Idle != 850 || len(cores) != 2 {
		t.Fatalf("unexpected proc stat: total=%+v cores=%+v", total, cores)
	}

	ticks, ok := ParseProcPIDStat("101205 (.vane-dictate-w) S 1 101205 101205 0 -1 4194304 1 0 0 0 120 35 0 0 20 0 7 0 12345 0 0\n")
	if !ok || ticks != 155 {
		t.Fatalf("unexpected pid stat: ok=%v ticks=%d", ok, ticks)
	}
}

func TestCollectorAndRender(t *testing.T) {
	root := t.TempDir()
	mustWrite := func(rel, content string) {
		t.Helper()
		full := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	mustWrite("sys/class/accel/accel0/device/ane_stats", "busy_ns 1000000000\njobs 1000\n")
	mustWrite("sys/class/accel/accel0/device/power/runtime_status", "active\n")
	mustWrite("sys/class/drm/card1/device/agx_stats", "pstate 0\nachieved_frequency_hz 0\nbusy_ns 500000000\n")
	mustWrite("sys/class/hwmon/hwmon3/power44_label", "Total System Power\n")
	mustWrite("sys/class/hwmon/hwmon3/power44_input", "5400000\n")
	mustWrite("sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "4044000\n")
	mustWrite("sys/devices/system/cpu/cpu1/cpufreq/cpuinfo_max_freq", "2424000\n")
	mustWrite("proc/stat", "cpu  100 0 0 900 0 0 0 0 0 0\ncpu0 50 0 0 450 0 0 0 0 0 0\ncpu1 50 0 0 450 0 0 0 0 0 0\n")
	mustWrite("proc/4242/cmdline", "/nix/store/x/bin/vane-dictate\x00daemon\x00--model\x00/m\x00")
	mustWrite("proc/4242/stat", "4242 (.vane-dictate-w) S 1 4242 4242 0 -1 0 0 0 0 0 100 20 0 0 20 0 1 0 1 0 0\n")
	mustWrite("proc/4242/status", "Name:\tvane-dictate\nVmRSS:\t131072 kB\n")
	fdDir := filepath.Join(root, "proc/4242/fd")
	if err := os.MkdirAll(fdDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.Symlink("/dev/accel/accel0", filepath.Join(fdDir, "10"))
	_ = os.Symlink("/dev/accel/accel0", filepath.Join(fdDir, "11"))
	_ = os.Symlink("/dmabuf:", filepath.Join(fdDir, "12"))

	col := NewCollector(root)
	t0 := time.Unix(1000, 0)
	_ = col.SampleNow(t0, daemon.StateSnapshot{Phase: daemon.PhaseIdle})

	// Advance 1s: ANE busy 750ms (+400 jobs), GPU busy 0ns, System CPU 10%, vane-dictate 4 ticks (2% of 2 cores).
	mustWrite("sys/class/accel/accel0/device/ane_stats", "busy_ns 1750000000\njobs 1400\n")
	mustWrite("proc/stat", "cpu  120 0 0 1080 0 0 0 0 0 0\ncpu0 60 0 0 540 0 0 0 0 0 0\ncpu1 60 0 0 540 0 0 0 0 0 0\n")
	mustWrite("proc/4242/stat", "4242 (.vane-dictate-w) S 1 4242 4242 0 -1 0 0 0 0 0 103 21 0 0 20 0 1 0 1 0 0\n")

	s := col.SampleNow(t0.Add(time.Second), daemon.StateSnapshot{
		Phase:       daemon.PhaseRecording,
		ModelLoaded: true,
		ModelName:   "nvidia/parakeet-tdt-0.6b-v3",
		PartialText: "running purely on apple neural engine",
		ElapsedS:    3.2,
	})

	if s.ANEPct < 74.5 || s.ANEPct > 75.5 {
		t.Fatalf("expected ANEPct ~75, got %.2f", s.ANEPct)
	}
	if s.ANEJobsPerS < 399 || s.ANEJobsPerS > 401 {
		t.Fatalf("expected ANEJobsPerS ~400, got %.2f", s.ANEJobsPerS)
	}
	if s.GPUPct != 0 {
		t.Fatalf("expected GPUPct 0, got %.2f", s.GPUPct)
	}
	if s.DaemonCPU < 1.9 || s.DaemonCPU > 2.1 {
		t.Fatalf("expected DaemonCPU ~2.0, got %.2f", s.DaemonCPU)
	}
	if s.AccelFDs != 2 || s.DMABufFDs != 1 || s.DRIFDs != 0 {
		t.Fatalf("unexpected fds: accel=%d dmabuf=%d dri=%d", s.AccelFDs, s.DMABufFDs, s.DRIFDs)
	}
	if s.PowerWatts < 5.39 || s.PowerWatts > 5.41 {
		t.Fatalf("unexpected power watts: %.2f", s.PowerWatts)
	}
	if len(s.CoreLabels) != 2 || s.CoreLabels[0] != "P0" || s.CoreLabels[1] != "E1" {
		t.Fatalf("unexpected core labels: %v", s.CoreLabels)
	}

	s.PastedText = "This demo runs on Apple Neural Engine with zero GPU usage."
	frame := RenderFrame(s, []float64{0, 20, 75}, []float64{0, 0, 0}, []float64{1, 2, 2}, []float64{5, 8, 10}, 100, 28)
	for _, want := range []string{
		"APPLE NEURAL ENGINE (ANE)",
		"75.0%",
		"400 jobs/s",
		"vane-dictate GPU fds: 0",
		"5.4 W",
		"PASTED TEXT",
		"This demo runs on Apple Neural Engine",
		"running purely on apple neural engine",
	} {
		if !strings.Contains(frame, want) {
			t.Fatalf("rendered frame missing %q", want)
		}
	}
}

func TestInputParserBracketedPasteAndCtrlKeys(t *testing.T) {
	var p inputParser

	// Bracketed paste with 'm', 'q', CR/LF, and Polish UTF-8 split byte-by-byte
	// must produce one inputPaste event and zero quit/switch events.
	payload := "\x1b[200~Make sure quiet mode works: Proszę zablokować moją kartę.\r\n\x1b[201~"
	var events []inputEvent
	for i := 0; i < len(payload); i++ {
		events = append(events, p.Feed([]byte{payload[i]})...)
	}
	if len(events) != 1 || events[0].kind != inputPaste {
		t.Fatalf("expected 1 inputPaste event, got %+v", events)
	}
	if !strings.Contains(events[0].text, "Make sure quiet mode works") || !strings.Contains(events[0].text, "moją kartę.") {
		t.Fatalf("unexpected paste text: %q", events[0].text)
	}

	// Plain 'm' and 'q' outside bracketed paste must be treated as text, not commands.
	evs := p.Feed([]byte("mqMQ"))
	if len(evs) != 4 {
		t.Fatalf("expected 4 text events, got %+v", evs)
	}
	for _, ev := range evs {
		if ev.kind != inputText {
			t.Fatalf("plain letter triggered command: %+v", ev)
		}
	}

	// Ctrl+M (0x0d) and Kitty CSI-u Ctrl+M trigger model switch.
	evs = p.Feed([]byte{0x0d})
	if len(evs) != 1 || evs[0].kind != inputSwitchModel {
		t.Fatalf("Ctrl+M (0x0d) got %+v, want inputSwitchModel", evs)
	}
	evs = p.Feed([]byte("\x1b[109;5u"))
	if len(evs) != 1 || evs[0].kind != inputSwitchModel {
		t.Fatalf("Kitty Ctrl+M got %+v, want inputSwitchModel", evs)
	}

	// Ctrl+U clears pasted text; Ctrl+Q and Ctrl+C quit.
	evs = p.Feed([]byte{0x15, 0x11, 0x03})
	if len(evs) != 3 || evs[0].kind != inputClearPaste || evs[1].kind != inputQuit || evs[2].kind != inputQuit {
		t.Fatalf("unexpected control events: %+v", evs)
	}
}

func TestLayoutRowsAndWrapText(t *testing.T) {
	for _, h := range []int{20, 24, 28, 36, 48} {
		ane, gpu, cpu, paste := layoutRows(h)
		total := 14 + ane + gpu + cpu + paste
		if total > h {
			t.Fatalf("height=%d overflowed: total=%d (ane=%d gpu=%d cpu=%d paste=%d)", h, total, ane, gpu, cpu, paste)
		}
		if paste < 2 {
			t.Fatalf("height=%d pasteRows=%d < 2", h, paste)
		}
	}

	joined := appendPastedText("First sentence.", "Second sentence.")
	if joined != "First sentence. Second sentence." {
		t.Fatalf("appendPastedText = %q", joined)
	}
	wrapped := wrapText("one two three four five", 10)
	if len(wrapped) < 2 {
		t.Fatalf("expected wrapping at width 10, got %v", wrapped)
	}
}

func TestRenderFrameExactBounds(t *testing.T) {
	s := Sample{
		ANEAvailable:    true,
		ANEPath:         "/sys/class/accel/accel0/device/ane_stats",
		ANEPct:          87.6,
		ANEJobsPerS:     482,
		ANEPower:        "active",
		GPUAvailable:    true,
		GPUPath:         "/sys/class/drm/card1/device/agx_stats",
		GPUPct:          0.4,
		GPUFreqMHz:      618,
		SysCPUPct:       12.3,
		CoreCPUPct:      []float64{5, 10, 15, 20, 5, 1},
		CoreLabels:      []string{"P0", "E1", "E2", "E3", "E4", "P5"},
		DaemonPID:       806030,
		DaemonCPU:       1.4,
		DaemonRSSMB:     128,
		AccelFDs:        27,
		DMABufFDs:       6,
		DRIFDs:          0,
		PowerAvailable:  true,
		PowerWatts:      5.4,
		AvailableModels: 2,
		PastedText:      "Apple Neural Engine running Parakeet TDT locally on Linux with zero GPU usage.",
		State: daemon.StateSnapshot{
			Phase:       daemon.PhaseRecording,
			ModelLoaded: true,
			ModelName:   "nvidia/parakeet-tdt-0.6b-v2",
			PartialText: "live streaming preview text",
			ElapsedS:    4.2,
		},
	}

	for _, sz := range [][2]int{{64, 20}, {80, 24}, {100, 28}, {118, 36}, {160, 48}} {
		w, h := sz[0], sz[1]
		frame := RenderFrame(s, []float64{10, 50, 88}, []float64{0, 0.4, 0}, []float64{1, 1.4, 1.2}, []float64{8, 12, 10}, w, h)
		lines := strings.Split(frame, "\r\n")
		if len(lines) > h {
			t.Fatalf("%dx%d: rendered %d lines > height %d", w, h, len(lines), h)
		}
		for i, ln := range lines {
			vl := visibleLen(ln)
			if vl > w {
				t.Fatalf("%dx%d line %d visibleLen=%d > width %d: %q", w, h, i, vl, w, ln)
			}
			// Card top, body, and bottom lines must match terminal width exactly.
			if strings.Contains(ln, "╭") || strings.Contains(ln, "╰") || strings.Contains(ln, "│") {
				if vl != w {
					t.Fatalf("%dx%d card line %d visibleLen=%d != width %d", w, h, i, vl, w)
				}
			}
		}
	}
}
