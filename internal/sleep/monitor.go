// Package sleep watches systemd-logind PrepareForSleep signals so the daemon
// can cleanly close ANE PreparedChains before deep sleep (s2r) on laptops like
// the MacBook Neo.
package sleep

import (
	"bufio"
	"context"
	"os/exec"
	"strings"
)

// WatchPrepareForSleep invokes onBeforeSleep whenever systemd-logind emits
// PrepareForSleep(true). It exits cleanly when ctx is cancelled or if busctl
// is unavailable.
func WatchPrepareForSleep(ctx context.Context, onBeforeSleep func()) {
	if _, err := exec.LookPath("busctl"); err != nil {
		return
	}
	cmd := exec.CommandContext(
		ctx,
		"busctl", "monitor", "--system",
		"--match", "type='signal',interface='org.freedesktop.login1.Manager',member='PrepareForSleep'",
	)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return
	}
	if err := cmd.Start(); err != nil {
		return
	}
	defer func() {
		_ = cmd.Wait()
	}()

	sc := bufio.NewScanner(stdout)
	inSignal := false
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if strings.Contains(line, "Member=PrepareForSleep") {
			inSignal = true
			continue
		}
		if inSignal && strings.HasPrefix(line, "BOOLEAN ") {
			inSignal = false
			if strings.Contains(line, "true") && onBeforeSleep != nil {
				onBeforeSleep()
			}
		}
	}
}
