package daemon

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/niteria/vane-dictate/internal/audio"
	"github.com/niteria/vane-dictate/internal/engine"
)

const maxUploadBytes = 64 << 20 // 64 MiB

func (d *Daemon) httpHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", d.handleHTTPHealth)
	mux.HandleFunc("POST /v1/audio/transcriptions", d.handleHTTPTranscriptions)
	return mux
}

func (d *Daemon) serveHTTP(ctx context.Context) error {
	srv := &http.Server{
		Addr:              d.cfg.HTTPAddr,
		Handler:           d.httpHandler(),
		ReadHeaderTimeout: 10 * time.Second,
	}
	ln, err := net.Listen("tcp", d.cfg.HTTPAddr)
	if err != nil {
		d.log.Printf("http listen %q failed: %v", d.cfg.HTTPAddr, err)
		return err
	}
	d.log.Printf("listening OpenAI-compatible STT API on http://%s", ln.Addr().String())

	go func() {
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}()

	if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func (d *Daemon) checkAuth(r *http.Request) bool {
	if d.cfg.APIKey == "" {
		return true
	}
	auth := r.Header.Get("Authorization")
	const prefix = "Bearer "
	if !strings.HasPrefix(auth, prefix) {
		return false
	}
	got := auth[len(prefix):]
	return subtle.ConstantTimeCompare([]byte(got), []byte(d.cfg.APIKey)) == 1
}

func (d *Daemon) handleHTTPHealth(w http.ResponseWriter, r *http.Request) {
	if !d.checkAuth(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	snap := d.State()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status":       "ok",
		"phase":        snap.Phase,
		"model_loaded": snap.ModelLoaded,
		"model_name":   snap.ModelName,
		"model_kind":   snap.ModelKind,
	})
}

func (d *Daemon) handleHTTPTranscriptions(w http.ResponseWriter, r *http.Request) {
	if !d.checkAuth(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxUploadBytes)
	if err := r.ParseMultipartForm(32 << 20); err != nil {
		http.Error(w, fmt.Sprintf("parse multipart form: %v", err), http.StatusBadRequest)
		return
	}
	if r.MultipartForm != nil {
		defer r.MultipartForm.RemoveAll()
	}

	file, _, err := r.FormFile("file")
	if err != nil {
		http.Error(w, "missing multipart field 'file'", http.StatusBadRequest)
		return
	}
	defer file.Close()

	raw, err := io.ReadAll(file)
	if err != nil {
		http.Error(w, fmt.Sprintf("read upload: %v", err), http.StatusBadRequest)
		return
	}
	samples, err := audio.DecodeWAV16kMono(raw, 16000)
	if err != nil {
		http.Error(w, fmt.Sprintf("decode wav: %v", err), http.StatusBadRequest)
		return
	}

	lang := strings.TrimSpace(r.FormValue("language"))
	if lang == "" {
		lang = d.cfg.DefaultLang
	}
	res, err := d.TranscribeSamples(samples, engine.Request{
		Language: lang,
		Task:     d.cfg.DefaultTask,
	})
	if err != nil {
		http.Error(w, fmt.Sprintf("transcribe: %v", err), http.StatusInternalServerError)
		return
	}

	format := strings.TrimSpace(r.FormValue("response_format"))
	switch format {
	case "text":
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = io.WriteString(w, res.Text+"\n")
	case "verbose_json":
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"task":     "transcribe",
			"language": lang,
			"duration": res.AudioDurationS,
			"text":     res.Text,
			"total_ms": res.TotalMS,
			"model":    res.ModelName,
			"chunks":   res.Chunks,
		})
	default:
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]string{
			"text": res.Text,
		})
	}
}
