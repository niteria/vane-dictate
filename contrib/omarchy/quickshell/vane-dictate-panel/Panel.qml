import QtQuick
import Quickshell
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons

Item {
  id: root
  implicitWidth: label.implicitWidth + 8
  implicitHeight: 22

  property string phase: "idle"
  property bool modelLoaded: false
  property string partialText: ""
  property real elapsedS: 0

  readonly property string runtimeDir: Quickshell.env("XDG_RUNTIME_DIR") || ""
  readonly property string statePath: runtimeDir !== "" ? (runtimeDir + "/vane-dictate/state.json") : ""

  FileView {
    id: stateFile
    path: root.statePath
    watchChanges: true
    onFileChanged: reload()
    onLoaded: {
      try {
        var parsed = JSON.parse(text())
        root.phase = parsed.phase || "idle"
        root.modelLoaded = parsed.model_loaded === true
        root.partialText = parsed.partial_text || ""
        root.elapsedS = parsed.elapsed_s || 0
      } catch (e) {}
    }
  }

  Text {
    id: label
    anchors.centerIn: parent
    text: {
      if (root.phase === "recording") {
        if (root.partialText !== "") {
          var t = root.partialText
          return "󰍬 " + (t.length > 36 ? "…" + t.slice(-35) : t)
        }
        return "󰍬 REC"
      }
      if (root.phase === "transcribing") return "󰔟 …"
      return "󰍬"
    }
    color: root.phase === "recording" ? Commons.Color.error : (root.phase === "transcribing" ? Commons.Color.warning : Commons.Color.foreground)
    opacity: (root.phase === "idle" && !root.modelLoaded) ? 0.55 : 1.0
    font.pixelSize: 13
  }

  MouseArea {
    anchors.fill: parent
    onClicked: Quickshell.execDetached(["omarchy-dictation", "toggle"])
  }
}
