// Package monitor implements a low-overhead terminal dashboard showing real-time
// Apple Neural Engine (ANE), Apple AGX GPU, CPU, and system power telemetry
// directly from Linux kernel sysfs/procfs counters alongside vane-dictate state.
package monitor

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"github.com/niteria/vane-dictate/internal/daemon"
)

// Options configures the live hardware telemetry monitor.
type Options struct {
	SocketPath string
	Interval   time.Duration
	SysRoot    string // defaults to "/"
	Out        io.Writer
	Once       bool // collect two samples and render one frame (non-interactive)
}

// ANEStats holds raw counters from /sys/class/accel/accel*/device/ane_stats.
type ANEStats struct {
	Available     bool
	Path          string
	BusyNS        uint64
	Jobs          uint64
	RuntimeStatus string // "active", "suspended", etc.
}

// GPUStats holds raw counters from /sys/class/drm/card*/device/agx_stats.
type GPUStats struct {
	Available bool
	Path      string
	BusyNS    uint64
	FreqHz    uint64
	FreqStale bool
	PState    string
}

// CPUCoreRaw holds jiffies from a single line of /proc/stat.
type CPUCoreRaw struct {
	Idle  uint64
	Total uint64
}

// ProcStats holds live stats for the running vane-dictate daemon process.
type ProcStats struct {
	PID       int
	CPUTicks  uint64 // utime + stime in USER_HZ ticks
	RSSBytes  uint64
	AccelFDs  int
	DMABufFDs int
	DRIFDs    int
}

// Sample represents a computed delta snapshot ready for rendering.
type Sample struct {
	Timestamp time.Time

	ANEAvailable bool
	ANEPath      string
	ANEPct       float64
	ANEJobsPerS  float64
	ANETotalJobs uint64
	ANEPower     string

	GPUAvailable bool
	GPUPath      string
	GPUPct       float64
	GPUFreqMHz   float64
	GPUIdle      bool

	SysCPUPct  float64
	CoreCPUPct []float64
	CoreLabels []string

	DaemonPID   int
	DaemonCPU   float64 // 0-100% of total system CPU (same scale as SysCPUPct)
	DaemonRSSMB float64
	AccelFDs    int
	DMABufFDs   int
	DRIFDs      int

	PowerAvailable bool
	PowerWatts     float64

	AvailableModels int
	Notice          string

	State daemon.StateSnapshot
}

// Collector reads kernel telemetry counters from SysRoot (default "/").
type Collector struct {
	sysRoot   string
	anePath   string
	anePwr    string
	gpuPath   string
	powerPath string

	coreLabels []string

	havePrev    bool
	prevTime    time.Time
	prevANE     ANEStats
	prevGPU     GPUStats
	prevTotal   CPUCoreRaw
	prevCores   []CPUCoreRaw
	prevProcPID int
	prevProcClk uint64
}

// NewCollector discovers ANE, AGX GPU, CPU topology, and SMC power sysfs paths.
func NewCollector(sysRoot string) *Collector {
	if sysRoot == "" {
		sysRoot = "/"
	}
	c := &Collector{sysRoot: sysRoot}
	c.anePath, c.anePwr = discoverANE(sysRoot)
	c.gpuPath = discoverGPU(sysRoot)
	c.powerPath = discoverSystemPower(sysRoot)
	c.coreLabels = discoverCoreLabels(sysRoot)
	return c
}

func discoverANE(root string) (statsPath, powerStatusPath string) {
	matches, _ := filepath.Glob(filepath.Join(root, "sys/class/accel/accel*/device/ane_stats"))
	sort.Strings(matches)
	if len(matches) == 0 {
		return "", ""
	}
	statsPath = matches[0]
	powerStatusPath = filepath.Join(filepath.Dir(statsPath), "power/runtime_status")
	return statsPath, powerStatusPath
}

func discoverGPU(root string) string {
	matches, _ := filepath.Glob(filepath.Join(root, "sys/class/drm/card*/device/agx_stats"))
	sort.Strings(matches)
	if len(matches) == 0 {
		return ""
	}
	return matches[0]
}

func discoverSystemPower(root string) string {
	matches, _ := filepath.Glob(filepath.Join(root, "sys/class/hwmon/hwmon*/power*_label"))
	sort.Strings(matches)
	for _, labelPath := range matches {
		b, err := os.ReadFile(labelPath)
		if err != nil {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(string(b)), "Total System Power") {
			return strings.TrimSuffix(labelPath, "_label") + "_input"
		}
	}
	return ""
}

func discoverCoreLabels(root string) []string {
	matches, _ := filepath.Glob(filepath.Join(root, "sys/devices/system/cpu/cpu[0-9]*"))
	type cpuFreq struct {
		idx     int
		maxFreq uint64
	}
	var cpus []cpuFreq
	for _, m := range matches {
		base := filepath.Base(m)
		idx, err := strconv.Atoi(strings.TrimPrefix(base, "cpu"))
		if err != nil {
			continue
		}
		var maxF uint64
		if b, err := os.ReadFile(filepath.Join(m, "cpufreq/cpuinfo_max_freq")); err == nil {
			maxF, _ = strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64)
		}
		cpus = append(cpus, cpuFreq{idx: idx, maxFreq: maxF})
	}
	sort.Slice(cpus, func(i, j int) bool { return cpus[i].idx < cpus[j].idx })
	if len(cpus) == 0 {
		return nil
	}
	var minF, maxF uint64
	for _, c := range cpus {
		if c.maxFreq == 0 {
			continue
		}
		if minF == 0 || c.maxFreq < minF {
			minF = c.maxFreq
		}
		if c.maxFreq > maxF {
			maxF = c.maxFreq
		}
	}
	hetero := minF > 0 && maxF > minF
	labels := make([]string, len(cpus))
	for i, c := range cpus {
		prefix := "C"
		if hetero {
			if c.maxFreq == maxF {
				prefix = "P"
			} else {
				prefix = "E"
			}
		}
		labels[i] = fmt.Sprintf("%s%d", prefix, c.idx)
	}
	return labels
}

// ParseANEStats parses the contents of /sys/class/accel/accel0/device/ane_stats.
func ParseANEStats(raw string) ANEStats {
	var st ANEStats
	sc := bufio.NewScanner(strings.NewReader(raw))
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		switch fields[0] {
		case "busy_ns":
			if v, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
				st.BusyNS = v
				st.Available = true
			}
		case "jobs":
			if v, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
				st.Jobs = v
			}
		}
	}
	return st
}

// ParseAGXStats parses the contents of /sys/class/drm/card1/device/agx_stats.
func ParseAGXStats(raw string) GPUStats {
	var st GPUStats
	sc := bufio.NewScanner(strings.NewReader(raw))
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		switch fields[0] {
		case "busy_ns":
			if v, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
				st.BusyNS = v
				st.Available = true
			}
		case "achieved_frequency_hz":
			if v, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
				st.FreqHz = v
			} else {
				st.FreqStale = true
			}
		case "pstate":
			st.PState = fields[1]
		}
	}
	return st
}

// ParseProcStat parses total and per-CPU jiffies from /proc/stat.
func ParseProcStat(raw string) (CPUCoreRaw, []CPUCoreRaw) {
	var total CPUCoreRaw
	var cores []CPUCoreRaw
	sc := bufio.NewScanner(strings.NewReader(raw))
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "cpu") {
			if len(cores) > 0 {
				break
			}
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 5 {
			continue
		}
		var sum, idle uint64
		for i := 1; i < len(fields); i++ {
			v, err := strconv.ParseUint(fields[i], 10, 64)
			if err != nil {
				continue
			}
			sum += v
			// field 4 = idle, field 5 = iowait (1-indexed after cpu label: index 4, 5)
			if i == 4 || i == 5 {
				idle += v
			}
		}
		rec := CPUCoreRaw{Idle: idle, Total: sum}
		if fields[0] == "cpu" {
			total = rec
		} else {
			cores = append(cores, rec)
		}
	}
	return total, cores
}

// ParseProcPIDStat extracts utime + stime ticks from /proc/<pid>/stat.
func ParseProcPIDStat(raw string) (uint64, bool) {
	rp := strings.LastIndexByte(raw, ')')
	if rp < 0 || rp+2 >= len(raw) {
		return 0, false
	}
	fields := strings.Fields(raw[rp+2:])
	// After ") ", field[0] is state (field 3), so utime (field 14) is index 11 and stime (field 15) is index 12.
	if len(fields) < 13 {
		return 0, false
	}
	utime, err1 := strconv.ParseUint(fields[11], 10, 64)
	stime, err2 := strconv.ParseUint(fields[12], 10, 64)
	if err1 != nil || err2 != nil {
		return 0, false
	}
	return utime + stime, true
}

func (c *Collector) readANE() ANEStats {
	if c.anePath == "" {
		c.anePath, c.anePwr = discoverANE(c.sysRoot)
		if c.anePath == "" {
			return ANEStats{}
		}
	}
	b, err := os.ReadFile(c.anePath)
	if err != nil {
		return ANEStats{}
	}
	st := ParseANEStats(string(b))
	st.Path = trimSysRoot(c.sysRoot, c.anePath)
	if c.anePwr != "" {
		if pb, err := os.ReadFile(c.anePwr); err == nil {
			st.RuntimeStatus = strings.TrimSpace(string(pb))
		}
	}
	return st
}

func (c *Collector) readGPU() GPUStats {
	if c.gpuPath == "" {
		c.gpuPath = discoverGPU(c.sysRoot)
		if c.gpuPath == "" {
			return GPUStats{}
		}
	}
	b, err := os.ReadFile(c.gpuPath)
	if err != nil {
		return GPUStats{}
	}
	st := ParseAGXStats(string(b))
	st.Path = trimSysRoot(c.sysRoot, c.gpuPath)
	return st
}

func (c *Collector) readPower() (float64, bool) {
	if c.powerPath == "" {
		return 0, false
	}
	b, err := os.ReadFile(c.powerPath)
	if err != nil {
		return 0, false
	}
	uw, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64)
	if err != nil {
		return 0, false
	}
	return uw / 1e6, true
}

func (c *Collector) readDaemonProc() ProcStats {
	procDir := filepath.Join(c.sysRoot, "proc")
	entries, err := os.ReadDir(procDir)
	if err != nil {
		return ProcStats{}
	}
	var pid int
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		p, err := strconv.Atoi(e.Name())
		if err != nil || p <= 0 {
			continue
		}
		cmdBytes, err := os.ReadFile(filepath.Join(procDir, e.Name(), "cmdline"))
		if err != nil || len(cmdBytes) == 0 {
			continue
		}
		parts := strings.Split(strings.TrimRight(string(cmdBytes), "\x00"), "\x00")
		if len(parts) < 2 {
			continue
		}
		exe := filepath.Base(parts[0])
		if (exe == "vane-dictate" || exe == ".vane-dictate-wrapped") && parts[1] == "daemon" {
			pid = p
			break
		}
	}
	if pid == 0 {
		return ProcStats{}
	}
	ps := ProcStats{PID: pid}
	pidStr := strconv.Itoa(pid)
	if b, err := os.ReadFile(filepath.Join(procDir, pidStr, "stat")); err == nil {
		if ticks, ok := ParseProcPIDStat(string(b)); ok {
			ps.CPUTicks = ticks
		}
	}
	if b, err := os.ReadFile(filepath.Join(procDir, pidStr, "status")); err == nil {
		sc := bufio.NewScanner(bytes.NewReader(b))
		for sc.Scan() {
			line := sc.Text()
			if strings.HasPrefix(line, "VmRSS:") {
				fields := strings.Fields(line)
				if len(fields) >= 2 {
					if kb, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
						ps.RSSBytes = kb * 1024
					}
				}
				break
			}
		}
	}
	fdDir := filepath.Join(procDir, pidStr, "fd")
	if fds, err := os.ReadDir(fdDir); err == nil {
		for _, fd := range fds {
			target, err := os.Readlink(filepath.Join(fdDir, fd.Name()))
			if err != nil {
				continue
			}
			switch {
			case strings.HasPrefix(target, "/dev/accel/"):
				ps.AccelFDs++
			case strings.HasPrefix(target, "/dmabuf") || strings.Contains(target, "dmabuf"):
				ps.DMABufFDs++
			case strings.HasPrefix(target, "/dev/dri/"):
				ps.DRIFDs++
			}
		}
	}
	return ps
}

func trimSysRoot(root, p string) string {
	if root == "" || root == "/" {
		return p
	}
	rel := strings.TrimPrefix(p, strings.TrimRight(root, "/"))
	if !strings.HasPrefix(rel, "/") {
		rel = "/" + rel
	}
	return rel
}

// SampleNow reads all counters and computes rates since the previous call.
func (c *Collector) SampleNow(now time.Time, state daemon.StateSnapshot) Sample {
	ane := c.readANE()
	gpu := c.readGPU()
	var total CPUCoreRaw
	var cores []CPUCoreRaw
	if b, err := os.ReadFile(filepath.Join(c.sysRoot, "proc/stat")); err == nil {
		total, cores = ParseProcStat(string(b))
	}
	proc := c.readDaemonProc()
	watts, hasWatts := c.readPower()

	s := Sample{
		Timestamp:      now,
		ANEAvailable:   ane.Available,
		ANEPath:        ane.Path,
		ANETotalJobs:   ane.Jobs,
		ANEPower:       ane.RuntimeStatus,
		GPUAvailable:   gpu.Available,
		GPUPath:        gpu.Path,
		GPUFreqMHz:     float64(gpu.FreqHz) / 1e6,
		GPUIdle:        gpu.FreqStale || gpu.FreqHz == 0,
		CoreLabels:     c.coreLabels,
		DaemonPID:      proc.PID,
		DaemonRSSMB:    float64(proc.RSSBytes) / (1024 * 1024),
		AccelFDs:       proc.AccelFDs,
		DMABufFDs:      proc.DMABufFDs,
		DRIFDs:         proc.DRIFDs,
		PowerAvailable: hasWatts,
		PowerWatts:     watts,
		State:          state,
	}
	if len(s.CoreLabels) != len(cores) {
		s.CoreLabels = make([]string, len(cores))
		for i := range cores {
			s.CoreLabels[i] = fmt.Sprintf("C%d", i)
		}
	}
	s.CoreCPUPct = make([]float64, len(cores))

	if c.havePrev {
		dtNS := float64(now.Sub(c.prevTime).Nanoseconds())
		dtS := dtNS / 1e9
		if dtNS > 0 {
			if ane.Available && c.prevANE.Available && ane.BusyNS >= c.prevANE.BusyNS {
				s.ANEPct = clampPct(float64(ane.BusyNS-c.prevANE.BusyNS) / dtNS * 100.0)
				if ane.Jobs >= c.prevANE.Jobs {
					s.ANEJobsPerS = float64(ane.Jobs-c.prevANE.Jobs) / dtS
				}
			}
			if gpu.Available && c.prevGPU.Available && gpu.BusyNS >= c.prevGPU.BusyNS {
				s.GPUPct = clampPct(float64(gpu.BusyNS-c.prevGPU.BusyNS) / dtNS * 100.0)
			}
			s.SysCPUPct = cpuDeltaPct(c.prevTotal, total)
			for i := 0; i < len(cores) && i < len(c.prevCores); i++ {
				s.CoreCPUPct[i] = cpuDeltaPct(c.prevCores[i], cores[i])
			}
			if proc.PID > 0 && proc.PID == c.prevProcPID && proc.CPUTicks >= c.prevProcClk {
				numCPUs := float64(len(cores))
				if numCPUs < 1 {
					numCPUs = 1
				}
				// Linux USER_HZ is 100 ticks/sec.
				const userHZ = 100.0
				cpuSecs := float64(proc.CPUTicks-c.prevProcClk) / userHZ
				s.DaemonCPU = clampPct((cpuSecs / (dtS * numCPUs)) * 100.0)
			}
		}
	}

	c.havePrev = true
	c.prevTime = now
	c.prevANE = ane
	c.prevGPU = gpu
	c.prevTotal = total
	c.prevCores = cores
	c.prevProcPID = proc.PID
	c.prevProcClk = proc.CPUTicks
	return s
}

func cpuDeltaPct(prev, cur CPUCoreRaw) float64 {
	if cur.Total <= prev.Total {
		return 0
	}
	dTotal := cur.Total - prev.Total
	var dIdle uint64
	if cur.Idle >= prev.Idle {
		dIdle = cur.Idle - prev.Idle
	}
	if dIdle > dTotal {
		dIdle = dTotal
	}
	return clampPct(float64(dTotal-dIdle) / float64(dTotal) * 100.0)
}

func clampPct(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 100 {
		return 100
	}
	return v
}

// ringBuffer stores fixed-capacity float64 history for sparkline rendering.
type ringBuffer struct {
	vals []float64
	max  int
}

func (r *ringBuffer) push(v float64) {
	r.vals = append(r.vals, v)
	if len(r.vals) > r.max {
		r.vals = r.vals[len(r.vals)-r.max:]
	}
}

func (r *ringBuffer) last(n int) []float64 {
	if n <= 0 {
		return nil
	}
	out := make([]float64, n)
	if len(r.vals) == 0 {
		return out
	}
	if len(r.vals) >= n {
		copy(out, r.vals[len(r.vals)-n:])
		return out
	}
	copy(out[n-len(r.vals):], r.vals)
	return out
}

// ANSI color palette (clean dark theme, high-contrast on screen recordings).
const (
	ansiReset   = "\x1b[0m"
	ansiBold    = "\x1b[1m"
	ansiDim     = "\x1b[2m"
	ansiCyan    = "\x1b[38;2;56;232;208m"  // ANE hero (bright cyan-mint)
	ansiCyanDim = "\x1b[38;2;24;110;104m"  // ANE dim fill
	ansiPurple  = "\x1b[38;2;167;139;250m" // GPU accent
	ansiPurpDim = "\x1b[38;2;76;64;118m"   // GPU dim fill
	ansiAmber   = "\x1b[38;2;251;191;36m"  // CPU accent
	ansiSlate   = "\x1b[38;2;120;132;150m" // System CPU / muted labels
	ansiBorder  = "\x1b[38;2;64;74;92m"    // Box borders
	ansiWhite   = "\x1b[38;2;238;242;248m" // Primary text
	ansiRedBg   = "\x1b[48;2;220;38;38m\x1b[38;2;255;255;255m\x1b[1m"
	ansiAmbBg   = "\x1b[48;2;217;119;6m\x1b[38;2;15;18;24m\x1b[1m"
	ansiGrnBg   = "\x1b[48;2;22;163;74m\x1b[38;2;255;255;255m\x1b[1m"
	ansiDimBg   = "\x1b[48;2;45;55;72m\x1b[38;2;203;213;225m\x1b[1m"
	ansiGreen   = "\x1b[38;2;74;222;128m"
	ansiRed     = "\x1b[38;2;248;113;113m"
)

// RenderFrame renders the full TUI frame into a string for a width x height terminal.
func RenderFrame(s Sample, aneHist, gpuHist, procCPUHist, sysCPUHist []float64, width, height int) string {
	if width < 64 {
		width = 64
	}
	if height < 20 {
		height = 20
	}
	inner := width - 4 // inside "│ " ... " │"
	if inner < 40 {
		inner = 40
	}

	var b strings.Builder
	b.Grow(8192)

	// Header banner
	badge := ansiDimBg + "  IDLE  " + ansiReset
	switch s.State.Phase {
	case daemon.PhaseRecording:
		badge = ansiRedBg + " ● REC " + fmt.Sprintf("%4.1fs ", s.State.ElapsedS) + ansiReset
	case daemon.PhaseTranscribing:
		badge = ansiAmbBg + " ● ANE TRANSCRIBING " + ansiReset
	case daemon.PhaseError:
		badge = ansiRedBg + " ! ERROR " + ansiReset
	default:
		if s.State.ModelLoaded {
			badge = ansiGrnBg + " ● ANE READY " + ansiReset
		}
	}

	powerText := ""
	if s.PowerAvailable {
		powerText = fmt.Sprintf("%sSystem Power:%s %s%.1f W%s", ansiSlate, ansiReset, ansiBold+ansiWhite, s.PowerWatts, ansiReset)
	}
	title := ansiBold + ansiWhite + "VANE-DICTATE" + ansiReset + ansiSlate + " · Apple Silicon Live Hardware Monitor" + ansiReset
	b.WriteString(" " + title + "   " + badge)
	if powerText != "" {
		b.WriteString("   " + powerText)
	}
	b.WriteString("\r\n")

	// Determine graph rows dynamically so everything fits cleanly in any terminal height.
	aneRows := 4
	gpuRows := 3
	cpuRows := 3
	if height >= 30 {
		aneRows = 5
		gpuRows = 4
		cpuRows = 4
	} else if height < 24 {
		aneRows = 3
		gpuRows = 2
		cpuRows = 2
	}

	// 1. ANE Card (Hero)
	anePowerBadge := ansiSlate + "POWER: unknown" + ansiReset
	if s.ANEPower == "active" {
		anePowerBadge = ansiGreen + ansiBold + "● ACTIVE" + ansiReset
	} else if s.ANEPower == "suspended" {
		anePowerBadge = ansiSlate + "○ SUSPENDED" + ansiReset
	}
	aneRight := fmt.Sprintf("%s%5.1f%%%s  %s%4.0f jobs/s%s  %s",
		ansiBold+ansiCyan, s.ANEPct, ansiReset,
		ansiWhite, s.ANEJobsPerS, ansiReset,
		anePowerBadge)
	if !s.ANEAvailable {
		aneRight = ansiRed + "ane_stats unavailable" + ansiReset
	}
	writeCardTop(&b, width, ansiCyan+ansiBold+"APPLE NEURAL ENGINE (ANE)"+ansiReset+ansiSlate+"  /dev/accel/accel0"+ansiReset, aneRight)
	aneMeta := fmt.Sprintf("  %s%d resident chains · %d zero-copy dmabufs%s", ansiWhite, s.AccelFDs, s.DMABufFDs, ansiReset)
	aneBarW := inner - visibleLen(aneMeta)
	if aneBarW < 12 {
		aneBarW = 12
	}
	aneBar := renderBar(s.ANEPct, aneBarW, ansiCyan, ansiCyanDim)
	writeCardLine(&b, width, aneBar+aneMeta)
	for _, row := range renderBrailleGraph(aneHist, inner, aneRows, ansiCyan) {
		writeCardLine(&b, width, row)
	}
	writeCardBottom(&b, width)

	// 2. GPU Card (Flatline proof)
	gpuFreq := ansiSlate + "0 MHz (asleep)" + ansiReset
	if !s.GPUIdle && s.GPUFreqMHz > 0 {
		gpuFreq = fmt.Sprintf("%s%.0f MHz%s", ansiWhite, s.GPUFreqMHz, ansiReset)
	}
	gpuFDLabel := ansiGreen + ansiBold + "vane-dictate GPU fds: 0" + ansiReset
	if s.DRIFDs > 0 {
		gpuFDLabel = fmt.Sprintf("%svane-dictate GPU fds: %d%s", ansiRed, s.DRIFDs, ansiReset)
	}
	gpuRight := fmt.Sprintf("%s%5.1f%%%s  %s  %s",
		ansiBold+ansiPurple, s.GPUPct, ansiReset, gpuFreq, gpuFDLabel)
	if !s.GPUAvailable {
		gpuRight = ansiSlate + "agx_stats unavailable" + ansiReset
	}
	writeCardTop(&b, width, ansiPurple+ansiBold+"APPLE AGX GPU"+ansiReset+ansiSlate+"  /dev/dri/renderD128"+ansiReset, gpuRight)
	gpuMeta := fmt.Sprintf("  %s%s%s", ansiSlate, "compositor only · zero inference work", ansiReset)
	gpuBarW := inner - visibleLen(gpuMeta)
	if gpuBarW < 12 {
		gpuBarW = 12
	}
	gpuBar := renderBar(s.GPUPct, gpuBarW, ansiPurple, ansiPurpDim)
	writeCardLine(&b, width, gpuBar+gpuMeta)
	for _, row := range renderBrailleGraph(gpuHist, inner, gpuRows, ansiPurple) {
		writeCardLine(&b, width, row)
	}
	writeCardBottom(&b, width)

	// 3. CPU Card (vane-dictate process % vs system %)
	cpuRight := fmt.Sprintf("%svane-dictate:%s %s%4.1f%%%s  %sSystem:%s %s%4.1f%%%s  %sRSS:%s %s%.0f MiB%s",
		ansiAmber, ansiReset, ansiBold+ansiAmber, s.DaemonCPU, ansiReset,
		ansiSlate, ansiReset, ansiWhite, s.SysCPUPct, ansiReset,
		ansiSlate, ansiReset, ansiWhite, s.DaemonRSSMB, ansiReset)
	writeCardTop(&b, width, ansiAmber+ansiBold+"CPU"+ansiReset+ansiSlate+"  /proc/stat + vane-dictate process"+ansiReset, cpuRight)
	var coreParts []string
	for i, pct := range s.CoreCPUPct {
		lbl := fmt.Sprintf("C%d", i)
		if i < len(s.CoreLabels) {
			lbl = s.CoreLabels[i]
		}
		coreParts = append(coreParts, fmt.Sprintf("%s%s%s %s%2.0f%%%s",
			ansiSlate, lbl, ansiReset, coreColor(pct), pct, ansiReset))
	}
	writeCardLine(&b, width, strings.Join(coreParts, "  "))
	for _, row := range renderDualBrailleGraph(procCPUHist, sysCPUHist, inner, cpuRows, ansiAmber, ansiSlate) {
		writeCardLine(&b, width, row)
	}
	writeCardBottom(&b, width)

	// Live preview / proof footer
	modelStr := s.State.ModelName
	if modelStr == "" {
		modelStr = "ANE model"
	}
	resStr := "standby"
	if s.State.ModelLoaded {
		resStr = "100% resident on ANE"
	} else if s.State.ModelLoading {
		resStr = "loading onto ANE..."
	}
	if s.State.PartialText != "" {
		preview := strings.TrimSpace(s.State.PartialText)
		maxPreview := width - 16
		if maxPreview < 20 {
			maxPreview = 20
		}
		preview = truncateRunesTail(preview, maxPreview)
		b.WriteString(fmt.Sprintf(" %sLive:%s %s%s%s\r\n", ansiCyan+ansiBold, ansiReset, ansiWhite, preview, ansiReset))
	} else if s.Notice != "" {
		b.WriteString(fmt.Sprintf(" %s%s%s\r\n", ansiAmber+ansiBold, truncateANSI(s.Notice, width-2), ansiReset))
	} else {
		keysHint := "[q] quit"
		if s.AvailableModels >= 2 {
			keysHint = fmt.Sprintf("[m] switch model (%d)  [q] quit", s.AvailableModels)
		}
		line := fmt.Sprintf(" %sModel:%s %s%s%s (%s)  %sPID:%s %d  %s%s%s",
			ansiSlate, ansiReset, ansiWhite, modelStr, ansiReset, resStr,
			ansiSlate, ansiReset, s.DaemonPID,
			ansiDim, keysHint, ansiReset)
		b.WriteString(truncateANSI(line, width) + ansiReset + "\r\n")
	}
	aneSrc := s.ANEPath
	if aneSrc == "" {
		aneSrc = "/sys/class/accel/accel0/device/ane_stats"
	}
	gpuSrc := s.GPUPath
	if gpuSrc == "" {
		gpuSrc = "/sys/class/drm/card1/device/agx_stats"
	}
	srcLine := fmt.Sprintf(" %sSources:%s %s · %s · /proc/stat", ansiDim, ansiReset+ansiSlate, aneSrc, gpuSrc)
	if visibleLen(srcLine) > width {
		srcLine = fmt.Sprintf(" %sSources:%s %s · %s · /proc/stat", ansiDim, ansiReset+ansiSlate,
			strings.TrimPrefix(aneSrc, "/sys/class/"), strings.TrimPrefix(gpuSrc, "/sys/class/"))
	}
	b.WriteString(truncateANSI(srcLine, width) + ansiReset)

	return b.String()
}

func coreColor(pct float64) string {
	switch {
	case pct >= 70:
		return ansiRed
	case pct >= 35:
		return ansiAmber
	default:
		return ansiWhite
	}
}

func renderBar(pct float64, width int, fg, bg string) string {
	if width < 4 {
		width = 4
	}
	filled := int((clampPct(pct) / 100.0) * float64(width))
	if pct > 0.5 && filled == 0 {
		filled = 1
	}
	if filled > width {
		filled = width
	}
	return fg + strings.Repeat("█", filled) + bg + strings.Repeat("░", width-filled) + ansiReset
}

// renderBrailleGraph draws a multi-row high-resolution Braille chart (2x horizontal, 4x vertical dots per cell).
func renderBrailleGraph(values []float64, cols, rows int, color string) []string {
	if cols < 4 {
		cols = 4
	}
	if rows < 1 {
		rows = 1
	}
	subW := cols * 2
	subH := rows * 4
	data := resampleTail(values, subW)

	lines := make([]string, rows)
	for r := 0; r < rows; r++ {
		var rowBuf strings.Builder
		rowBuf.WriteString(color)
		for c := 0; c < cols; c++ {
			var mask rune
			for dx := 0; dx < 2; dx++ {
				v := clampPct(data[c*2+dx])
				dots := int((v / 100.0) * float64(subH))
				if v > 0.3 && dots == 0 {
					dots = 1
				}
				// Row r from top (0 = highest values, rows-1 = baseline).
				for dy := 0; dy < 4; dy++ {
					yFromBottom := (rows-1-r)*4 + (3 - dy)
					if yFromBottom < dots {
						mask |= brailleBit(dx, dy)
					}
				}
			}
			if mask == 0 && r == rows-1 {
				// Subtle baseline dots along bottom row.
				rowBuf.WriteString(ansiBorder + "⣀" + color)
			} else {
				rowBuf.WriteRune(0x2800 | mask)
			}
		}
		rowBuf.WriteString(ansiReset)
		lines[r] = rowBuf.String()
	}
	return lines
}

// renderDualBrailleGraph overlays primary (bright) on top of secondary (muted) on the same 0-100% scale.
func renderDualBrailleGraph(primary, secondary []float64, cols, rows int, priColor, secColor string) []string {
	if cols < 4 {
		cols = 4
	}
	if rows < 1 {
		rows = 1
	}
	subW := cols * 2
	subH := rows * 4
	pData := resampleTail(primary, subW)
	sData := resampleTail(secondary, subW)

	lines := make([]string, rows)
	for r := 0; r < rows; r++ {
		var rowBuf strings.Builder
		for c := 0; c < cols; c++ {
			var pMask, sMask rune
			for dx := 0; dx < 2; dx++ {
				pv := clampPct(pData[c*2+dx])
				sv := clampPct(sData[c*2+dx])
				pDots := int((pv / 100.0) * float64(subH))
				if pv > 0.3 && pDots == 0 {
					pDots = 1
				}
				sDots := int((sv / 100.0) * float64(subH))
				if sv > 0.3 && sDots == 0 {
					sDots = 1
				}
				for dy := 0; dy < 4; dy++ {
					yFromBottom := (rows-1-r)*4 + (3 - dy)
					if yFromBottom < pDots {
						pMask |= brailleBit(dx, dy)
					}
					if yFromBottom < sDots {
						sMask |= brailleBit(dx, dy)
					}
				}
			}
			switch {
			case pMask != 0:
				rowBuf.WriteString(priColor)
				rowBuf.WriteRune(0x2800 | pMask | sMask)
			case sMask != 0:
				rowBuf.WriteString(secColor)
				rowBuf.WriteRune(0x2800 | sMask)
			case r == rows-1:
				rowBuf.WriteString(ansiBorder + "⣀")
			default:
				rowBuf.WriteByte(' ')
			}
		}
		rowBuf.WriteString(ansiReset)
		lines[r] = rowBuf.String()
	}
	return lines
}

func brailleBit(dx, dy int) rune {
	// Standard Unicode Braille dot mapping (dx: 0=left, 1=right; dy: 0=top..3=bottom).
	table := [2][4]rune{
		{0x01, 0x02, 0x04, 0x40},
		{0x08, 0x10, 0x20, 0x80},
	}
	return table[dx][dy]
}

func resampleTail(vals []float64, n int) []float64 {
	out := make([]float64, n)
	if len(vals) == 0 || n <= 0 {
		return out
	}
	if len(vals) >= n {
		copy(out, vals[len(vals)-n:])
		return out
	}
	copy(out[n-len(vals):], vals)
	return out
}

func writeCardTop(b *strings.Builder, width int, left, right string) {
	lw := visibleLen(left)
	rw := visibleLen(right)
	dashCount := width - 6 - lw - rw
	if dashCount < 1 {
		dashCount = 1
	}
	b.WriteString(ansiBorder + "╭─ " + ansiReset + left + ansiBorder + " " + strings.Repeat("─", dashCount) + " " + ansiReset + right + ansiBorder + " ─╮" + ansiReset + "\r\n")
}

func writeCardLine(b *strings.Builder, width int, content string) {
	inner := width - 4
	vis := visibleLen(content)
	if vis > inner {
		content = truncateANSI(content, inner)
		vis = visibleLen(content)
	}
	pad := inner - vis
	if pad < 0 {
		pad = 0
	}
	b.WriteString(ansiBorder + "│ " + ansiReset + content + strings.Repeat(" ", pad) + ansiBorder + " │" + ansiReset + "\r\n")
}

func writeCardBottom(b *strings.Builder, width int) {
	b.WriteString(ansiBorder + "╰" + strings.Repeat("─", width-2) + "╯" + ansiReset + "\r\n")
}

func visibleLen(s string) int {
	n := 0
	inEsc := false
	for _, r := range s {
		if inEsc {
			if (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') {
				inEsc = false
			}
			continue
		}
		if r == 0x1b {
			inEsc = true
			continue
		}
		n++
	}
	return n
}

func truncateANSI(s string, maxVisible int) string {
	var b strings.Builder
	n := 0
	inEsc := false
	for _, r := range s {
		if inEsc {
			b.WriteRune(r)
			if (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') {
				inEsc = false
			}
			continue
		}
		if r == 0x1b {
			inEsc = true
			b.WriteRune(r)
			continue
		}
		if n >= maxVisible {
			break
		}
		b.WriteRune(r)
		n++
	}
	return b.String()
}

func truncateRunesTail(s string, maxRunes int) string {
	runes := []rune(s)
	if len(runes) <= maxRunes {
		return s
	}
	if maxRunes <= 3 {
		return string(runes[len(runes)-maxRunes:])
	}
	return "…" + string(runes[len(runes)-(maxRunes-1):])
}

// Run starts the live terminal monitor until ctx is cancelled or the user presses q / Ctrl+C.
func Run(ctx context.Context, opts Options) error {
	if opts.Interval <= 0 {
		opts.Interval = 200 * time.Millisecond
	}
	if opts.Out == nil {
		opts.Out = os.Stdout
	}
	if opts.SocketPath == "" {
		opts.SocketPath = daemon.DefaultSocketPath()
	}

	collector := NewCollector(opts.SysRoot)

	// Watch live daemon state in background.
	var stateMu sync.RWMutex
	var curState daemon.StateSnapshot
	var noticeText string
	var noticeUntil time.Time
	var switching bool

	setNotice := func(msg string, dur time.Duration) {
		stateMu.Lock()
		noticeText = msg
		noticeUntil = time.Now().Add(dur)
		stateMu.Unlock()
	}
	getNotice := func(now time.Time) string {
		stateMu.RLock()
		defer stateMu.RUnlock()
		if now.Before(noticeUntil) {
			return noticeText
		}
		return ""
	}

	if resp, err := daemon.Send(opts.SocketPath, daemon.RPCRequest{Action: "status"}); err == nil && resp.OK {
		curState = resp.State
	}

	if !opts.Once {
		pr, pw := io.Pipe()
		go func() {
			_ = daemon.Watch(opts.SocketPath, false, pw)
		}()
		go func() {
			defer pr.Close()
			sc := bufio.NewScanner(pr)
			sc.Buffer(make([]byte, 4096), 256*1024)
			for sc.Scan() {
				var st daemon.StateSnapshot
				if err := json.Unmarshal(sc.Bytes(), &st); err == nil {
					stateMu.Lock()
					curState = st
					stateMu.Unlock()
				}
			}
		}()
		go func() {
			<-ctx.Done()
			_ = pw.Close()
		}()
	}

	getState := func() daemon.StateSnapshot {
		stateMu.RLock()
		defer stateMu.RUnlock()
		return curState
	}

	// Prime baseline sample.
	_ = collector.SampleNow(time.Now(), getState())

	aneHist := &ringBuffer{max: 512}
	gpuHist := &ringBuffer{max: 512}
	procCPUHist := &ringBuffer{max: 512}
	sysCPUHist := &ringBuffer{max: 512}

	if opts.Once {
		time.Sleep(opts.Interval)
		st := getState()
		sample := collector.SampleNow(time.Now(), st)
		sample.AvailableModels = len(daemon.DiscoverModels(st.ModelPath))
		aneHist.push(sample.ANEPct)
		gpuHist.push(sample.GPUPct)
		procCPUHist.push(sample.DaemonCPU)
		sysCPUHist.push(sample.SysCPUPct)
		w, h := termSize(opts.Out)
		_, err := io.WriteString(opts.Out, RenderFrame(sample, aneHist.vals, gpuHist.vals, procCPUHist.vals, sysCPUHist.vals, w, h)+"\n")
		return err
	}

	// Enter alternate screen, hide cursor, and enable raw stdin for instant 'm'/'q' keys.
	restoreTerm := enterRawMode(os.Stdin)
	defer restoreTerm()

	_, _ = io.WriteString(opts.Out, "\x1b[?1049h\x1b[?25l\x1b[2J")
	defer func() {
		_, _ = io.WriteString(opts.Out, "\x1b[?25h\x1b[?1049l")
	}()

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	// Listen for 'q'/'Q'/Esc/Ctrl+C to quit, or 'm'/'M' to live-switch models.
	go func() {
		var buf [8]byte
		for {
			n, err := os.Stdin.Read(buf[:])
			if err != nil || n == 0 {
				return
			}
			for _, ch := range buf[:n] {
				switch ch {
				case 'q', 'Q', 3, 27:
					cancel()
					return
				case 'm', 'M':
					stateMu.Lock()
					if switching {
						stateMu.Unlock()
						continue
					}
					switching = true
					stateMu.Unlock()
					setNotice("Switching ANE model...", 3*time.Second)
					go func() {
						defer func() {
							stateMu.Lock()
							switching = false
							stateMu.Unlock()
						}()
						resp, err := daemon.Send(opts.SocketPath, daemon.RPCRequest{Action: "switch_model"})
						if err != nil {
							setNotice("Switch failed: "+err.Error(), 3*time.Second)
							return
						}
						if !resp.OK {
							setNotice("Switch failed: "+resp.Error, 3*time.Second)
							return
						}
						stateMu.Lock()
						curState = resp.State
						stateMu.Unlock()
						name := resp.State.ModelName
						if name == "" {
							name = filepath.Base(resp.State.ModelPath)
						}
						setNotice("Switched → "+name, 2500*time.Millisecond)
					}()
				}
			}
		}
	}()

	ticker := time.NewTicker(opts.Interval)
	defer ticker.Stop()

	for {
		select {
		case <-runCtx.Done():
			return nil
		case now := <-ticker.C:
			st := getState()
			sample := collector.SampleNow(now, st)
			sample.AvailableModels = len(daemon.DiscoverModels(st.ModelPath))
			sample.Notice = getNotice(now)
			aneHist.push(sample.ANEPct)
			gpuHist.push(sample.GPUPct)
			procCPUHist.push(sample.DaemonCPU)
			sysCPUHist.push(sample.SysCPUPct)
			w, h := termSize(opts.Out)
			frame := "\x1b[H" + RenderFrame(sample, aneHist.vals, gpuHist.vals, procCPUHist.vals, sysCPUHist.vals, w, h) + "\x1b[J"
			if _, err := io.WriteString(opts.Out, frame); err != nil {
				return err
			}
		}
	}
}

type winsize struct {
	Row    uint16
	Col    uint16
	Xpixel uint16
	Ypixel uint16
}

func termSize(w io.Writer) (int, int) {
	f, ok := w.(*os.File)
	if !ok {
		return 100, 28
	}
	var ws winsize
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), uintptr(syscall.TIOCGWINSZ), uintptr(unsafe.Pointer(&ws)))
	if errno != 0 || ws.Col == 0 || ws.Row == 0 {
		return 100, 28
	}
	return int(ws.Col), int(ws.Row)
}

func enterRawMode(f *os.File) func() {
	if f == nil {
		return func() {}
	}
	var orig syscall.Termios
	if _, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), uintptr(syscall.TCGETS), uintptr(unsafe.Pointer(&orig))); errno != 0 {
		return func() {}
	}
	raw := orig
	raw.Lflag &^= syscall.ECHO | syscall.ICANON
	raw.Cc[syscall.VMIN] = 1
	raw.Cc[syscall.VTIME] = 0
	if _, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), uintptr(syscall.TCSETS), uintptr(unsafe.Pointer(&raw))); errno != 0 {
		return func() {}
	}
	return func() {
		_, _, _ = syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), uintptr(syscall.TCSETS), uintptr(unsafe.Pointer(&orig)))
	}
}
