"""
Ponto de entrada do aplicativo desktop NeuroRunner.
Executa tudo em um único processo (sem relançar o .exe), compatível com
PyInstaller --onefile no Windows e execução normal em Python.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading

from ai_server import AITelemetryServer
from editor_game import NeuroRunnerApp


def _run_brain_viewer_thread(port: int, stop_event: threading.Event) -> None:
    try:
        from brain_viewer import BrainViewerApp

        viewer = BrainViewerApp(port=port, stop_event=stop_event)
        viewer.run()
    except Exception as exc:
        print(f"[Aviso] Janela do Cérebro da IA encerrada: {exc}")


def main() -> None:
    if getattr(sys, "frozen", False):
        app_dir = os.path.dirname(sys.executable)
        resource_dir = getattr(sys, "_MEIPASS", app_dir)
    else:
        app_dir = os.path.dirname(os.path.abspath(__file__))
        resource_dir = app_dir

    # 1. Inicia o servidor local da IA
    server = AITelemetryServer()
    port = server.start()

    stop_event = threading.Event()
    viewer_proc = None
    viewer_thread = None

    # 2. Abre a janela do Cérebro da IA
    # No Windows (e em .exe), roda em thread dedicada no mesmo processo (nunca relança o .exe).
    # Apenas no macOS em modo Python puro usa subprocesso, pois AppKit exige thread principal.
    if sys.platform == "darwin" and not getattr(sys, "frozen", False):
        viewer_script = os.path.join(app_dir, "brain_viewer.py")
        viewer_proc = subprocess.Popen([sys.executable, viewer_script, str(port)], cwd=app_dir)
    else:
        viewer_thread = threading.Thread(
            target=_run_brain_viewer_thread,
            args=(port, stop_event),
            daemon=True,
        )
        viewer_thread.start()

    # 3. Inicia a janela principal do editor/jogo
    try:
        app = NeuroRunnerApp(server=server, base_dir=app_dir, resource_dir=resource_dir)
        app.run()
    finally:
        stop_event.set()
        server.stop()
        if viewer_proc is not None and viewer_proc.poll() is None:
            viewer_proc.terminate()
            try:
                viewer_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                viewer_proc.kill()
        if viewer_thread is not None:
            viewer_thread.join(timeout=1.5)


if __name__ == "__main__":
    main()
