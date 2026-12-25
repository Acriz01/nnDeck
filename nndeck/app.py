"""Start nnDeck: the local server plus a window.

    python -m nndeck              open the window
    python -m nndeck --browser    use the normal browser instead
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import traceback

import uvicorn

from . import __version__, config, server

EXIT_TEXT = {
    "zh-Hant": "還有工作正在進行。現在關閉的話，訓練會從最近一次存檔的地方中斷，下次開啟後可以按「繼續」。要關閉嗎？",
    "zh-Hans": "还有工作正在进行。现在关闭的话，训练会从最近一次存档的地方中断，下次打开后可以按“继续”。要关闭吗？",
    "en": "Work is still running. If you close now, training is interrupted at its last save and can be resumed "
          "next time. Close anyway?",
}


def free_port(preferred: int = 47860) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("no free port")


class Bridge:
    """What the page may ask of the window: the system's own file dialogs, and showing a folder."""

    def __init__(self):
        self._window = None

    def pick_folder(self) -> str:
        import webview
        got = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        return got[0] if got else ""

    def pick_file(self, description: str, pattern: str) -> str:
        import webview
        got = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=(f"{description} ({pattern})",))
        return got[0] if got else ""

    def show_folder(self, path: str) -> None:
        # Only folders inside the workspace, and only ever opened, never executed.
        target = os.path.realpath(path)
        base = os.path.realpath(config.workspace().base)
        if os.name == "nt" and os.path.isdir(target) and os.path.commonpath([base, target]) == base:
            os.startfile(target)                     # noqa: S606

    def save_text(self, name: str, text: str) -> bool:
        import webview
        got = self._window.create_file_dialog(webview.FileDialog.SAVE, save_filename=name)
        if not got:
            return False
        with open(got if isinstance(got, str) else got[0], "w", encoding="utf-8", newline="") as f:
            f.write(text)
        return True


def main() -> None:
    parser = argparse.ArgumentParser(prog="nndeck")
    parser.add_argument("--browser", action="store_true", help="open in the default browser")
    parser.add_argument("--no-open", action="store_true", help="only start the server and print the address")
    parser.add_argument("--port", type=int, default=47860)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    port = free_port(args.port)
    app = server.create_app()
    app.state.port = port
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info" if args.debug else "warning",
                                        access_log=args.debug))
    threading.Thread(target=web.run, daemon=True).start()
    for _ in range(200):
        if web.started:
            break
        time.sleep(0.05)
    running = config.USERDATA / "running.json"
    config.write_json(running, {"port": port, "pid": os.getpid(), "version": __version__})
    url = f"http://127.0.0.1:{port}/open?key={server.WINDOW_KEY}"
    try:
        if args.no_open or args.browser:
            print(url, flush=True)
            if args.browser:
                import webbrowser
                webbrowser.open(url)
            while web.started and not web.should_exit:
                time.sleep(0.5)
        else:
            _window(url, app.state.center, args.debug)
    except KeyboardInterrupt:
        pass
    finally:
        app.state.center.shutdown()
        running.unlink(missing_ok=True)
        web.should_exit = True
        time.sleep(0.3)


def _window(url: str, center, debug: bool) -> None:
    import webview
    bridge = Bridge()
    window = webview.create_window("nnDeck", url, js_api=bridge, width=1440, height=900, min_size=(1000, 640),
                                   background_color="#E8EEF1")
    bridge._window = window

    def closing():
        if not center.running():
            return True
        lang = config.load()["language"]
        return window.create_confirmation_dialog("nnDeck", EXIT_TEXT.get(lang, EXIT_TEXT["en"]))

    window.events.closing += closing
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.start(debug=debug, private_mode=False, storage_path=str(config.USERDATA / "window"))


def _log_without_console() -> None:
    """Started by nnDeck.exe there is no console, and sys.stdout is None, which several libraries
    do not expect. Their messages go to a file instead, and it starts empty every time."""
    if sys.stdout is None or sys.stderr is None:
        config.USERDATA.mkdir(parents=True, exist_ok=True)
        stream = open(config.USERDATA / "nnDeck_log.txt", "w", encoding="utf-8", errors="replace", buffering=1)
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream


def run() -> None:
    """Entry of the launcher: there is no console, so problems go to a file and a message box."""
    try:
        _log_without_console()
        main()
    except Exception:                                # noqa: BLE001
        text = traceback.format_exc()
        try:
            config.USERDATA.mkdir(parents=True, exist_ok=True)
            (config.USERDATA / "start_error.txt").write_text(text, encoding="utf-8")
        except OSError:
            pass
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f"nnDeck could not start.\n\n{text[-900:]}", "nnDeck", 0x10)
        print(text, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run()
