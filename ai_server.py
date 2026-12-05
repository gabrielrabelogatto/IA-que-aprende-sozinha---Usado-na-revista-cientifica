"""
Servidor local da IA (TCP em 127.0.0.1) para transmitir o estado do cérebro
da IA em tempo real para a janela separada do visualizador da rede neural.
"""
from __future__ import annotations

import json
import socket
import threading
from typing import Dict, List


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 50571


class AITelemetryServer:
    """Servidor TCP leve que envia snapshots JSON da rede neural ativa."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._clients: List[socket.socket] = []
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._last_payload: bytes = b""

    def start(self) -> int:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._sock.bind((self.host, self.port))
        except OSError:
            # Caso a porta padrão esteja ocupada, usa porta livre automática
            self._sock.bind((self.host, 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(4)
        self._sock.settimeout(0.5)
        self._running = True
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        return self.port

    def _accept_loop(self) -> None:
        while self._running and self._sock is not None:
            try:
                conn, _ = self._sock.accept()
                conn.setblocking(False)
                with self._lock:
                    self._clients.append(conn)
                    if self._last_payload:
                        try:
                            conn.sendall(self._last_payload)
                        except OSError:
                            pass
            except socket.timeout:
                continue
            except OSError:
                break

    def broadcast(self, state: Dict) -> None:
        if not self._running:
            return
        data = (json.dumps(state, separators=(",", ":")) + "\n").encode("utf-8")
        self._last_payload = data
        dead: List[socket.socket] = []
        with self._lock:
            for client in self._clients:
                try:
                    client.sendall(data)
                except BlockingIOError:
                    # Buffer cheio momentaneamente; ignora este frame
                    continue
                except OSError:
                    dead.append(client)
            for d in dead:
                self._clients.remove(d)
                try:
                    d.close()
                except OSError:
                    pass

    def stop(self) -> None:
        self._running = False
        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients.clear()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
