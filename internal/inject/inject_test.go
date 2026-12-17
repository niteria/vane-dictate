package inject

import (
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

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

func TestHyprlandSocketPasteProtocol(t *testing.T) {
	xdg, err := os.MkdirTemp("/tmp", "vdh-*")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(xdg) })
	sig := "s1"
	sockDir := filepath.Join(xdg, "hypr", sig)
	if err := os.MkdirAll(sockDir, 0o700); err != nil {
		t.Fatal(err)
	}
	sockPath := filepath.Join(sockDir, ".socket.sock")
	ln, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	var (
		mu   sync.Mutex
		cmds []string
	)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 2; i++ {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			buf := make([]byte, 256)
			n, _ := conn.Read(buf)
			req := strings.TrimSpace(string(buf[:n]))
			mu.Lock()
			cmds = append(cmds, req)
			mu.Unlock()
			if req == "j/activewindow" {
				_, _ = io.WriteString(conn, `{"class":"com.mitchellh.ghostty","initialClass":"com.mitchellh.ghostty"}`)
			} else {
				_, _ = io.WriteString(conn, "ok")
			}
			_ = conn.Close()
		}
	}()

	t.Setenv("XDG_RUNTIME_DIR", xdg)
	t.Setenv("HYPRLAND_INSTANCE_SIGNATURE", sig)

	sc, err := hyprlandPasteShortcut()
	if err != nil {
		t.Fatalf("hyprlandPasteShortcut: %v", err)
	}
	if sc != "CTRL SHIFT, V, activewindow" {
		t.Fatalf("shortcut = %q, want terminal CTRL SHIFT, V", sc)
	}
	if err := hyprlandDispatchShortcut(sc); err != nil {
		t.Fatalf("hyprlandDispatchShortcut: %v", err)
	}
	<-done

	mu.Lock()
	defer mu.Unlock()
	if len(cmds) != 2 || cmds[0] != "j/activewindow" || cmds[1] != "dispatch sendshortcut CTRL SHIFT, V, activewindow" {
		t.Fatalf("unexpected socket commands: %v", cmds)
	}
}
