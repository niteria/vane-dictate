// Package inject inserts transcribed text into the currently focused Wayland
// application, preserving Unicode/Polish diacritics and optionally restoring
// the user's clipboard afterward.
package inject

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os/exec"
	"strings"
	"time"
)

// Mode selects how transcribed text is delivered to the focused window.
type Mode string

const (
	// ModeUniversal copies text to the Wayland clipboard, sends Ctrl+Shift+V in
	// terminals or Ctrl+V elsewhere via Hyprland (falling back to wtype), and
	// restores the previous text clipboard.
	ModeUniversal Mode = "universal"
	// ModeWtype simulates keyboard typing via wtype.
	ModeWtype Mode = "wtype"
	// ModeClipboard copies text to the clipboard without pasting.
	ModeClipboard Mode = "clipboard"
	// ModeNone skips injection (used with --print or external paste scripts).
	ModeNone Mode = "none"
)

// Injector delivers transcribed text to the desktop.
type Injector interface {
	Inject(text string) error
}

// WaylandInjector implements ModeUniversal, ModeWtype, ModeClipboard, and ModeNone.
type WaylandInjector struct {
	Mode             Mode
	PreserveClip     bool
	PasteSettleDelay time.Duration
	RestoreDelay     time.Duration
}

// DefaultTerminalClasses lists Hyprland window classes that expect Ctrl+Shift+V.
var DefaultTerminalClasses = map[string]bool{
	"alacritty":                true,
	"kitty":                    true,
	"foot":                     true,
	"footclient":               true,
	"ghostty":                  true,
	"com.mitchellh.ghostty":    true,
	"org.codeberg.dnkl.foot":   true,
	"wezterm":                  true,
	"org.wezfurlong.wezterm":   true,
	"com.raggesilver.blackbox": true,
	"org.gnome.console":        true,
	"org.gnome.terminal":       true,
	"org.kde.konsole":          true,
	"xfce4-terminal":           true,
	"com.alacritty.alacritty":  true,
}

// IsTerminalClass reports whether a Hyprland window class is a terminal emulator.
func IsTerminalClass(class string) bool {
	return DefaultTerminalClasses[strings.ToLower(strings.TrimSpace(class))]
}

// Inject delivers text according to w.Mode.
func (w WaylandInjector) Inject(text string) error {
	if text == "" || w.Mode == ModeNone {
		return nil
	}
	switch w.Mode {
	case "", ModeUniversal:
		return w.injectUniversal(text)
	case ModeWtype:
		return exec.Command("wtype", "--", text).Run()
	case ModeClipboard:
		return wlCopy(text)
	default:
		return fmt.Errorf("unsupported output mode %q", w.Mode)
	}
}

func (w WaylandInjector) injectUniversal(text string) error {
	var prevClip []byte
	var hadPrev bool
	if w.PreserveClip {
		if out, err := exec.Command("wl-paste", "--no-newline", "--type", "text/plain;charset=utf-8").Output(); err == nil {
			prevClip = out
			hadPrev = true
		}
	}

	if err := wlCopy(text); err != nil {
		// Fall back to wtype if wl-copy is missing.
		if wErr := exec.Command("wtype", "--", text).Run(); wErr == nil {
			return nil
		}
		return fmt.Errorf("wl-copy: %w", err)
	}

	settle := w.PasteSettleDelay
	if settle <= 0 {
		settle = 50 * time.Millisecond
	}
	time.Sleep(settle)

	if err := hyprlandPaste(); err != nil {
		// Fallback to wtype Ctrl+V / Shift+Insert when Hyprland isn't available.
		_ = exec.Command("wtype", "-M", "shift", "-k", "Insert", "-m", "shift").Run()
	}

	if w.PreserveClip && hadPrev {
		restoreDelay := w.RestoreDelay
		if restoreDelay <= 0 {
			restoreDelay = 200 * time.Millisecond
		}
		go func(prev []byte, delay time.Duration) {
			time.Sleep(delay)
			_ = wlCopyBytes(prev)
		}(prevClip, restoreDelay)
	}
	return nil
}

func wlCopy(text string) error {
	return wlCopyBytes([]byte(text))
}

func wlCopyBytes(b []byte) error {
	cmd := exec.Command("wl-copy")
	cmd.Stdin = bytes.NewReader(b)
	return cmd.Run()
}

func hyprlandPaste() error {
	out, err := exec.Command("hyprctl", "activewindow", "-j").Output()
	if err != nil {
		return err
	}
	var win struct {
		Class        string `json:"class"`
		InitialClass string `json:"initialClass"`
	}
	if err := json.Unmarshal(out, &win); err != nil {
		return err
	}
	shortcut := "CTRL, V, activewindow"
	if IsTerminalClass(win.Class) || IsTerminalClass(win.InitialClass) {
		shortcut = "CTRL SHIFT, V, activewindow"
	}
	return exec.Command("hyprctl", "dispatch", "sendshortcut", shortcut).Run()
}
