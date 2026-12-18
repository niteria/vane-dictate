{
  description = "vane-dictate — local Apple Neural Engine voice dictation daemon built on vane";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    vane = {
      url = "github:aurora-silicon/vane/main";
      flake = false;
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      vane,
    }:
    let
      systems = [
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});

      mkPackage =
        pkgs:
        pkgs.stdenv.mkDerivation {
          pname = "vane-dictate";
          version = "0.1.0";
          src = pkgs.lib.cleanSource ./.;

          nativeBuildInputs = [
            pkgs.go
            pkgs.makeWrapper
            pkgs.pkg-config
          ];
          buildInputs = [
            pkgs.gtk3
            pkgs.gtk-layer-shell
          ];
          dontConfigure = true;

          buildPhase = ''
            runHook preBuild
            export HOME="$TMPDIR"
            export GOCACHE="$TMPDIR/go-cache"
            export GOPATH="$TMPDIR/go"
            export GOPROXY=off

            cp -r ${vane} "$TMPDIR/vane-src"
            chmod -R u+w "$TMPDIR/vane-src"
            go mod edit -replace="github.com/aurora-silicon/vane=$TMPDIR/vane-src"

            CGO_ENABLED=0 go build -trimpath -o vane-dictate ./cmd/vane-dictate
            $CC -O2 -Wall -Wextra cmd/vane-dictate-overlay/main.c \
              $(pkg-config --cflags --libs gtk+-3.0 gtk-layer-shell-0) -lm \
              -o vane-dictate-overlay
            runHook postBuild
          '';

          installPhase = ''
            runHook preInstall
            install -Dm755 vane-dictate "$out/bin/vane-dictate"
            install -Dm755 vane-dictate-overlay "$out/bin/vane-dictate-overlay"
            wrapProgram "$out/bin/vane-dictate" \
              --prefix PATH : "${
                pkgs.lib.makeBinPath [
                  pkgs.pipewire
                  pkgs.wl-clipboard
                  pkgs.wtype
                  pkgs.playerctl
                  pkgs.systemd
                ]
              }"
            install -Dm644 contrib/omarchy/systemd/vane-dictate.service \
              "$out/share/vane-dictate/systemd/vane-dictate.service"
            install -Dm755 contrib/omarchy/bin/omarchy-dictation-vane \
              "$out/share/vane-dictate/omarchy/omarchy-dictation-vane"
            install -Dm755 contrib/omarchy/bin/omarchy-install-dictation-vane \
              "$out/share/vane-dictate/omarchy/omarchy-install-dictation-vane"
            install -Dm755 contrib/omarchy/bin/omarchy-remove-dictation-vane \
              "$out/share/vane-dictate/omarchy/omarchy-remove-dictation-vane"
            install -Dm644 contrib/omarchy/quickshell/vane-dictate-panel/manifest.json \
              "$out/share/vane-dictate/omarchy-plugin/vane-dictate-panel/manifest.json"
            install -Dm644 contrib/omarchy/quickshell/vane-dictate-panel/Panel.qml \
              "$out/share/vane-dictate/omarchy-plugin/vane-dictate-panel/Panel.qml"
            runHook postInstall
          '';

          meta = with pkgs.lib; {
            description = "Local Apple Neural Engine voice dictation daemon powered by vane";
            mainProgram = "vane-dictate";
            license = licenses.mit;
            platforms = systems;
          };
        };
    in
    {
      packages = forAllSystems (
        _system: pkgs: rec {
          vane-dictate = mkPackage pkgs;
          default = vane-dictate;
        }
      );

      checks = forAllSystems (
        _system: pkgs: {
          go-test = pkgs.runCommandCC "vane-dictate-go-test" { nativeBuildInputs = [ pkgs.go ]; } ''
            cp -r ${pkgs.lib.cleanSource ./.} work
            cp -r ${vane} vane-src
            chmod -R u+w work vane-src
            cd work
            go mod edit -replace="github.com/aurora-silicon/vane=$PWD/../vane-src"

            export HOME="$TMPDIR"
            export GOCACHE="$TMPDIR/go-cache"
            export GOPATH="$TMPDIR/go"
            export GOPROXY=off

            unformatted=$(gofmt -l .)
            if [ -n "$unformatted" ]; then
              echo "Unformatted Go files: $unformatted" >&2
              exit 1
            fi
            go vet ./...
            CGO_ENABLED=1 go test -race -v ./...
            touch "$out"
          '';
        }
      );

      devShells = forAllSystems (
        _system: pkgs: {
          default = pkgs.mkShell {
            packages = [
              pkgs.go
              pkgs.pipewire
              pkgs.wl-clipboard
              pkgs.wtype
              pkgs.playerctl
            ];
          };
        }
      );

      homeManagerModules.default =
        {
          config,
          lib,
          pkgs,
          ...
        }:
        let
          cfg = config.services.vane-dictate;
          pkg = cfg.package;
          args = [
            "daemon"
            "--model"
            cfg.modelPath
            "--kind"
            cfg.kind
            "--output"
            cfg.outputMode
            "--idle-unload"
            cfg.idleUnload
          ]
          ++ lib.optionals cfg.preload [ "--preload" ]
          ++ lib.optionals cfg.pauseMedia [ "--pause-media" ]
          ++ lib.optionals (!cfg.livePreview) [ "--live-preview=false" ]
          ++ lib.optionals (!cfg.preserveClipboard) [ "--preserve-clipboard=false" ]
          ++ lib.optionals (cfg.language != "") [
            "--lang"
            cfg.language
          ]
          ++ lib.optionals (cfg.httpAddr != "") [
            "--http"
            cfg.httpAddr
          ]
          ++ cfg.extraArgs;
        in
        {
          options.services.vane-dictate = {
            enable = lib.mkEnableOption "Vane Apple Neural Engine voice dictation daemon";
            package = lib.mkOption {
              type = lib.types.package;
              default = self.packages.${pkgs.stdenv.hostPlatform.system}.vane-dictate;
              description = "The vane-dictate package to install.";
            };
            modelPath = lib.mkOption {
              type = lib.types.str;
              default = "${config.xdg.dataHome}/vane-dictate/model";
              description = "Path to the compiled vane STT bundle directory (Parakeet, Whisper, or Moonshine).";
            };
            kind = lib.mkOption {
              type = lib.types.enum [
                "auto"
                "parakeet"
                "whisper"
                "moonshine"
              ];
              default = "auto";
              description = "STT model architecture (auto-detected from manifest by default).";
            };
            language = lib.mkOption {
              type = lib.types.str;
              default = "en";
              description = "Default Whisper language hint (ignored by Parakeet-TDT, which auto-detects 25 languages).";
            };
            outputMode = lib.mkOption {
              type = lib.types.enum [
                "universal"
                "wtype"
                "clipboard"
                "none"
              ];
              default = "universal";
              description = "Wayland text insertion strategy.";
            };
            preserveClipboard = lib.mkOption {
              type = lib.types.bool;
              default = true;
              description = "Save and restore UTF-8 clipboard contents in universal paste mode.";
            };
            preload = lib.mkOption {
              type = lib.types.bool;
              default = false;
              description = "Load ANE model immediately on service startup instead of warming concurrently during speech.";
            };
            idleUnload = lib.mkOption {
              type = lib.types.str;
              default = "5m";
              description = "Unload ANE chains after this idle duration (0 disables).";
            };
            pauseMedia = lib.mkOption {
              type = lib.types.bool;
              default = false;
              description = "Pause active MPRIS media players while recording.";
            };
            livePreview = lib.mkOption {
              type = lib.types.bool;
              default = true;
              description = "Run periodic ANE partial transcription while recording for live HUD preview.";
            };
            overlay.enable = lib.mkOption {
              type = lib.types.bool;
              default = true;
              description = "Run the floating Wayland layer-shell live-preview HUD overlay.";
            };
            httpAddr = lib.mkOption {
              type = lib.types.str;
              default = "";
              example = "127.0.0.1:8086";
              description = "Optional OpenAI-compatible /v1/audio/transcriptions listen address.";
            };
            extraArgs = lib.mkOption {
              type = lib.types.listOf lib.types.str;
              default = [ ];
              description = "Additional flags passed to `vane-dictate daemon`.";
            };
          };

          config = lib.mkIf cfg.enable {
            home.packages = [ pkg ];
            systemd.user.services.vane-dictate = {
              Unit = {
                Description = "Vane Apple Neural Engine dictation daemon";
                After = [
                  "graphical-session.target"
                  "pipewire.service"
                ];
                PartOf = [ "graphical-session.target" ];
              };
              Service = {
                ExecStart = "${pkg}/bin/vane-dictate ${lib.escapeShellArgs args}";
                Restart = "on-failure";
                RestartSec = 2;
                KillMode = "control-group";
                TimeoutStopSec = 10;
              };
              Install = {
                WantedBy = [ "graphical-session.target" ];
              };
            };
            systemd.user.services.vane-dictate-overlay = lib.mkIf cfg.overlay.enable {
              Unit = {
                Description = "Vane ANE dictation live-preview Wayland overlay";
                After = [
                  "graphical-session.target"
                  "vane-dictate.service"
                ];
                PartOf = [ "graphical-session.target" ];
              };
              Service = {
                ExecStart = "${pkg}/bin/vane-dictate-overlay";
                Restart = "on-failure";
                RestartSec = 2;
                KillMode = "control-group";
              };
              Install = {
                WantedBy = [ "graphical-session.target" ];
              };
            };
          };
        };
    };
}
