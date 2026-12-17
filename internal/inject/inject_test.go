package inject

import "testing"

func TestIsTerminalClass(t *testing.T) {
	for _, cls := range []string{"Alacritty", "kitty", "com.mitchellh.ghostty", "foot"} {
		if !IsTerminalClass(cls) {
			t.Errorf("IsTerminalClass(%q) = false, want true", cls)
		}
	}
	for _, cls := range []string{"brave-browser", "org.telegram.desktop", "firefox", ""} {
		if IsTerminalClass(cls) {
			t.Errorf("IsTerminalClass(%q) = true, want false", cls)
		}
	}
}

func TestModeNoneIsNoop(t *testing.T) {
	inj := WaylandInjector{Mode: ModeNone}
	if err := inj.Inject("zażółć gęślą jaźń"); err != nil {
		t.Fatalf("ModeNone Inject failed: %v", err)
	}
}
