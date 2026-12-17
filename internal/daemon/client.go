package daemon

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"time"
)

// Send sends a single RPCRequest to the running daemon over socketPath and
// waits for its RPCResponse.
func Send(socketPath string, req RPCRequest) (RPCResponse, error) {
	if socketPath == "" {
		socketPath = DefaultSocketPath()
	}
	conn, err := net.DialTimeout("unix", socketPath, 2*time.Second)
	if err != nil {
		return RPCResponse{}, fmt.Errorf("connect to vane-dictate daemon (%s): %w", socketPath, err)
	}
	defer conn.Close()

	if err := writeJSONLine(conn, req); err != nil {
		return RPCResponse{}, fmt.Errorf("send request: %w", err)
	}
	sc := bufio.NewScanner(conn)
	sc.Buffer(make([]byte, 4096), 1<<20)
	if !sc.Scan() {
		if err := sc.Err(); err != nil {
			return RPCResponse{}, fmt.Errorf("read response: %w", err)
		}
		return RPCResponse{}, fmt.Errorf("daemon closed connection")
	}
	var resp RPCResponse
	if err := json.Unmarshal(sc.Bytes(), &resp); err != nil {
		return RPCResponse{}, fmt.Errorf("parse response: %w", err)
	}
	return resp, nil
}

// Watch connects to the daemon and streams newline-delimited state updates
// (or Waybar JSON when waybar==true) to w, automatically reconnecting if the
// daemon restarts.
func Watch(socketPath string, waybar bool, w io.Writer) error {
	if socketPath == "" {
		socketPath = DefaultSocketPath()
	}
	firstConnect := true
	for {
		conn, err := net.DialTimeout("unix", socketPath, 2*time.Second)
		if err != nil {
			if firstConnect && waybar {
				// Emit an idle empty state immediately so Waybar doesn't wait blankly.
				raw, _ := json.Marshal(WaybarMessage{Text: "", Alt: "stopped", Tooltip: "vane-dictate daemon not running", Class: "stopped"})
				_, _ = w.Write(append(raw, '\n'))
				firstConnect = false
			}
			time.Sleep(1 * time.Second)
			continue
		}
		firstConnect = false
		if err := writeJSONLine(conn, RPCRequest{Action: "watch", Waybar: waybar}); err != nil {
			_ = conn.Close()
			time.Sleep(500 * time.Millisecond)
			continue
		}
		sc := bufio.NewScanner(conn)
		sc.Buffer(make([]byte, 4096), 256*1024)
		for sc.Scan() {
			line := append(sc.Bytes(), '\n')
			if _, err := w.Write(line); err != nil {
				_ = conn.Close()
				return err
			}
		}
		_ = conn.Close()
		time.Sleep(500 * time.Millisecond)
	}
}
