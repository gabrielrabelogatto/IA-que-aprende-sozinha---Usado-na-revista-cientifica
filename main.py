"""
Ponto de entrada do aplicativo desktop NeuroRunner.
Ao abrir:
1. Inicia o servidor local da IA (telemetria em tempo real).
2. Abre a janela separada do Cérebro da IA (rede neural).
3. Abre a janela principal do Editor Sandbox + Simulação.
"""
from __future__ import annotations

import os
import subprocess
import sys

from ai_server import AITelemetryServer
from editor_game import NeuroRunnerApp


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. Inicia o servidor local da IA
    server = AITelemetryServer()
    port = server.start()

    # 2. Abre a janela separada do Cérebro da IA em processo independente
    viewer_proc = None
    viewer_script = os.path.join(base_dir, "brain_viewer.py")
    try:
        viewer_proc = subprocess.Popen(
            [sys.executable, viewer_script, str(port)],
            cwd=base_dir,
        )
    except Exception as exc:
        print(f"[Aviso] Não foi possível abrir a janela do Cérebro da IA: {exc}")

    # 3. Inicia a janela principal do editor/jogo
    try:
        app = NeuroRunnerApp(server=server, base_dir=base_dir)
        app.run()
    finally:
        server.stop()
        if viewer_proc is not None and viewer_proc.poll() is None:
            viewer_proc.terminate()
            try:
                viewer_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                viewer_proc.kill()


if __name__ == "__main__":
    main()
