// Package daemon implements the persistent vane-dictate user service:
// Unix socket IPC, on-demand PipeWire recording, background ANE model warm-up,
// live streaming preview, idle/sleep unloading, Waybar streaming status, and
// an optional OpenAI-compatible /v1/audio/transcriptions HTTP server.
package daemon

import (
	"fmt"
	"os"
	"path/filepath"
)

// Phase represents the current lifecycle state of the dictation daemon.
type Phase string

const (
	PhaseIdle         Phase = "idle"
	PhaseRecording    Phase = "recording"
	PhaseTranscribing Phase = "transcribing"
	PhaseError        Phase = "error"
)

// RPCRequest is a single newline-delimited JSON command sent over the Unix control socket.
type RPCRequest struct {
	Action    string `json:"action"` // start | stop | toggle | cancel | status | unload | watch | switch_model
	PrintOnly bool   `json:"print_only,omitempty"`
	Language  string `json:"language,omitempty"`
	Waybar    bool   `json:"waybar,omitempty"`
	ModelPath string `json:"model_path,omitempty"`
}

// RPCResponse is the newline-delimited JSON reply to a control command.
type RPCResponse struct {
	OK        bool          `json:"ok"`
	Error     string        `json:"error,omitempty"`
	Action    string        `json:"action,omitempty"`
	Text      string        `json:"text,omitempty"`
	NoSpeech  bool          `json:"no_speech,omitempty"`
	TotalMS   float64       `json:"total_ms,omitempty"`
	AudioSecs float64       `json:"audio_s,omitempty"`
	State     StateSnapshot `json:"state"`
}

// StateSnapshot describes the daemon's current observable state.
type StateSnapshot struct {
	Phase         Phase   `json:"phase"`
	ModelLoaded   bool    `json:"model_loaded"`
	ModelLoading  bool    `json:"model_loading,omitempty"`
	ModelName     string  `json:"model_name,omitempty"`
	ModelPath     string  `json:"model_path,omitempty"`
	ModelKind     string  `json:"model_kind,omitempty"`
	ResidencyMode string  `json:"residency_mode,omitempty"`
	PartialText   string  `json:"partial_text,omitempty"`
	AudioLevel    float32 `json:"audio_level,omitempty"`
	ElapsedS      float64 `json:"elapsed_s,omitempty"`
	LastError     string  `json:"last_error,omitempty"`
}

// WaybarMessage matches Waybar's custom module JSON schema.
type WaybarMessage struct {
	Text    string `json:"text"`
	Alt     string `json:"alt"`
	Tooltip string `json:"tooltip"`
	Class   string `json:"class"`
}

// ToWaybar converts a StateSnapshot into a Waybar custom module JSON payload.
func (s StateSnapshot) ToWaybar() WaybarMessage {
	modelLabel := s.ModelName
	if modelLabel == "" {
		modelLabel = "ANE"
	}
	residency := "standby (0 MiB ANE)"
	if s.ModelLoaded {
		residency = "resident on ANE"
	} else if s.ModelLoading {
		residency = "warming ANE..."
	}

	switch s.Phase {
	case PhaseRecording:
		secs := int(s.ElapsedS)
		tooltip := fmt.Sprintf("Dictating (%s, %s)\nClick or press hotkey to finish", modelLabel, residency)
		if s.PartialText != "" {
			tooltip = fmt.Sprintf("%s\n\n%s", s.PartialText, tooltip)
		}
		return WaybarMessage{
			Text:    fmt.Sprintf("󰍬 %d:%02d", secs/60, secs%60),
			Alt:     "recording",
			Tooltip: tooltip,
			Class:   "recording",
		}
	case PhaseTranscribing:
		return WaybarMessage{
			Text:    "󰔟 …",
			Alt:     "transcribing",
			Tooltip: fmt.Sprintf("Transcribing on ANE (%s)", modelLabel),
			Class:   "transcribing",
		}
	case PhaseError:
		return WaybarMessage{
			Text:    "󰍭",
			Alt:     "error",
			Tooltip: fmt.Sprintf("Dictation error: %s", s.LastError),
			Class:   "error",
		}
	default:
		text := ""
		if s.ModelLoaded {
			text = "󰍬"
		}
		return WaybarMessage{
			Text:    text,
			Alt:     "idle",
			Tooltip: fmt.Sprintf("Vane Dictate (%s, %s)\nClick to toggle dictation", modelLabel, residency),
			Class:   "idle",
		}
	}
}

// DefaultRuntimeDir returns $XDG_RUNTIME_DIR/vane-dictate (or /tmp/vane-dictate-<uid>).
func DefaultRuntimeDir() string {
	if dir := os.Getenv("XDG_RUNTIME_DIR"); dir != "" {
		return filepath.Join(dir, "vane-dictate")
	}
	return filepath.Join(os.TempDir(), fmt.Sprintf("vane-dictate-%d", os.Getuid()))
}

// DefaultSocketPath returns the default Unix control socket path.
func DefaultSocketPath() string {
	return filepath.Join(DefaultRuntimeDir(), "control.sock")
}

// DefaultStatePath returns the default atomic JSON state file path.
func DefaultStatePath() string {
	return filepath.Join(DefaultRuntimeDir(), "state.json")
}
