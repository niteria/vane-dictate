# vane-dictate

[![vane-dictate live dictation demo on Apple Silicon Linux](assets/demo.webp)](https://x.com/niteria/status/2134380122098864247)

---

Local, zero-subscription voice dictation daemon for Linux on Apple Silicon (MacBook Neo H17 / M-series), bundling pure-Go Parakeet, Whisper, and Moonshine inference engines built directly on [vane](https://github.com/aurora-silicon/vane)'s Go ANE SDK (`pkg/ane`, `pkg/fp16`).

## Features

- **Pure-Go, direct ANE inference:** Imports `github.com/aurora-silicon/vane/pkg/{ane,fp16}` directly and bundles its own pure-Go Parakeet, Whisper, and Moonshine inference engines — zero Python, PyTorch, ONNX Runtime, CoreML, or cloud calls at runtime.
- **Auto-detecting STT bundles:** Point `--model` at any compiled Parakeet-TDT (25 languages incl. Polish + English, 17–21× RT), Whisper, or Moonshine bundle.
- **Laptop-friendly memory & battery hygiene:**
  - **Concurrent warm-up:** Starts PipeWire recording immediately (`<5 ms`) and prepares ANE chains in the background while you speak, then releases all `/dev/accel/accel0` FDs and DMA surfaces after `--idle-unload` (default `5m`) and before systemd `PrepareForSleep` (deep sleep / `s2r`).
  - **Zero idle mic draw:** Spawns `pw-record` only while actively recording.
- **Long-audio chunking:** Automatically splits utterances longer than the model bucket on quiet pauses in the last 25% of each window.
- **Wayland text insertion:** `universal` mode preserves Unicode/Polish diacritics across terminals (`Alacritty`, `kitty`, `foot`, `ghostty`, `wezterm` → `Ctrl+Shift+V`) and GUI apps (`Ctrl+V`) while restoring your clipboard.
- **Waybar & Omarchy ready:**
  - `vane-dictate watch` streams zero-polling Waybar JSON.
  - `contrib/omarchy/` includes `omarchy-dictation-vane`, installer/remover scripts, `PKGBUILD`, and a Quickshell top-bar widget.
  - Optional `--http 127.0.0.1:8086` exposes OpenAI-compatible `POST /v1/audio/transcriptions` + `GET /health` (compatible with Omarchy Voice / `omarchy-local-ai` and standard Whisper API clients).

## Usage

```sh
# Start daemon (defaults to ~/.local/share/vane-dictate/model)
vane-dictate daemon --model ~/.local/share/vane-dictate/model

# Control from Hyprland keybinds or scripts
vane-dictate toggle
vane-dictate start
vane-dictate stop           # transcribes & pastes
vane-dictate stop --print   # prints transcript to stdout (exit 4 if no speech)
vane-dictate cancel
vane-dictate status --json
vane-dictate unload         # immediately release ANE DMA memory
vane-dictate watch          # streaming Waybar JSON
```

## NixOS / Home Manager

Import `homeManagerModules.default` and enable `services.vane-dictate`:

```nix
services.vane-dictate = {
  enable = true;
  modelPath = "/home/you/.local/share/vane-dictate/parakeet-tdt-0.6b-v3";
  idleUnload = "5m";
};
```

Bind `ALT + SPACE` in Hyprland:

```ini
bind = ALT, SPACE, exec, vane-dictate toggle
```

And add a Waybar module:

```jsonc
"custom/dictation": {
  "exec": "vane-dictate watch",
  "return-type": "json",
  "format": "{}",
  "tooltip": true,
  "on-click": "vane-dictate toggle",
  "on-click-right": "vane-dictate cancel"
}
```
