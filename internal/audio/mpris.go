package audio

import (
	"os/exec"
	"strings"
)

// MediaPauser pauses active MPRIS players during dictation and resumes only
// the ones it paused.
type MediaPauser struct {
	Enabled bool
	paused  []string
}

// Pause pauses any currently playing MPRIS players via playerctl.
func (m *MediaPauser) Pause() {
	if !m.Enabled {
		return
	}
	m.paused = nil
	out, err := exec.Command("playerctl", "-a", "metadata", "--format", "{{playerName}}\t{{status}}").Output()
	if err != nil {
		return
	}
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		fields := strings.SplitN(line, "\t", 2)
		if len(fields) == 2 && strings.TrimSpace(fields[1]) == "Playing" {
			name := strings.TrimSpace(fields[0])
			if name != "" && exec.Command("playerctl", "-p", name, "pause").Run() == nil {
				m.paused = append(m.paused, name)
			}
		}
	}
}

// Resume resumes players paused by Pause.
func (m *MediaPauser) Resume() {
	if !m.Enabled || len(m.paused) == 0 {
		return
	}
	for _, name := range m.paused {
		_ = exec.Command("playerctl", "-p", name, "play").Run()
	}
	m.paused = nil
}
