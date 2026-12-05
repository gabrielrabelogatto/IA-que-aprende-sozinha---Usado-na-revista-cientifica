"""
Janela separada do Cérebro da IA (Tkinter, estilo dark limpo).
Conecta-se ao servidor local da IA (127.0.0.1) e exibe em tempo real
as camadas, pesos e ativações da rede neural da IA monitorada.
"""
from __future__ import annotations

import json
import socket
import sys
import threading
import time
import tkinter as tk
from typing import Dict, Optional


BG = "#0D1017"
PANEL = "#151A24"
BORDER = "#242C3D"
TEXT_MAIN = "#E6EDF3"
TEXT_MUTED = "#8B949E"
POS_COLOR = (56, 189, 248)   # Ciano (peso positivo)
NEG_COLOR = (244, 63, 94)    # Coral (peso negativo)
ACTIVE_OUT = "#10B981"       # Esmeralda quando ação disparada


def rgb_to_hex(rgb) -> str:
    r, g, b = [max(0, min(255, int(c))) for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def lerp_color(c1, c2, t: float) -> str:
    t = max(0.0, min(1.0, t))
    return rgb_to_hex((
        c1[0] + (c2[0] - c1[0]) * t,
        c1[1] + (c2[1] - c1[1]) * t,
        c1[2] + (c2[2] - c1[2]) * t,
    ))


class BrainViewerApp:
    def __init__(self, host: str = "127.0.0.1", port: int = 50571, stop_event: Optional[threading.Event] = None):
        self.stop_event = stop_event
        self.host = host
        self.port = port
        self.latest_state: Optional[Dict] = None
        self._lock = threading.Lock()
        self._running = True
        self._connected = False

        self.root = tk.Tk()
        self.root.title("Cérebro da IA — Rede Neural")
        self.root.configure(bg=BG)
        self.root.geometry("460x540+60+80")
        self.root.minsize(420, 480)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()

        self._net_thread = threading.Thread(target=self._socket_loop, daemon=True)
        self._net_thread.start()

        self._schedule_render()

    def _build_ui(self) -> None:
        # Cabeçalho minimalista
        header = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        header.pack(fill="x", padx=14, pady=(14, 8))

        top_row = tk.Frame(header, bg=PANEL)
        top_row.pack(fill="x", padx=12, pady=(10, 4))

        self.title_lbl = tk.Label(
            top_row,
            text="CÉREBRO DA IA",
            fg=TEXT_MAIN,
            bg=PANEL,
            font=("Segoe UI", 11, "bold"),
        )
        self.title_lbl.pack(side="left")

        self.badge_lbl = tk.Label(
            top_row,
            text="AGUARDANDO PLAY",
            fg="#94A3B8",
            bg="#1E2534",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
        )
        self.badge_lbl.pack(side="right")

        self.sub_lbl = tk.Label(
            header,
            text="Conectado ao servidor local • Inicie a simulação",
            fg=TEXT_MUTED,
            bg=PANEL,
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.sub_lbl.pack(fill="x", padx=12, pady=(0, 10))

        # Canvas da rede neural
        self.canvas = tk.Canvas(
            self.root,
            bg=BG,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self.canvas.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        # Rodapé de legenda limpa
        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=16, pady=(0, 12))

        tk.Label(
            footer,
            text="● Peso + (Ativa)",
            fg=rgb_to_hex(POS_COLOR),
            bg=BG,
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(0, 12))

        tk.Label(
            footer,
            text="● Peso − (Inibe)",
            fg=rgb_to_hex(NEG_COLOR),
            bg=BG,
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(0, 12))

        self.dist_lbl = tk.Label(
            footer,
            text="Progresso: 0%",
            fg=TEXT_MUTED,
            bg=BG,
            font=("Segoe UI", 8, "bold"),
        )
        self.dist_lbl.pack(side="right")

    def _socket_loop(self) -> None:
        buf = ""
        while self._running:
            sock = None
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(2.0)
                sock.connect((self.host, self.port))
                self._connected = True
                sock.settimeout(0.5)
                while self._running:
                    try:
                        chunk = sock.recv(8192)
                        if not chunk:
                            break
                        buf += chunk.decode("utf-8", errors="ignore")
                        while "\n" in buf:
                            line, buf = buf.split("\n", 1)
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                data = json.loads(line)
                                with self._lock:
                                    self.latest_state = data
                            except json.JSONDecodeError:
                                pass
                    except socket.timeout:
                        continue
            except OSError:
                self._connected = False
                time.sleep(0.5)
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass

    def _schedule_render(self) -> None:
        if not self._running or (self.stop_event is not None and self.stop_event.is_set()):
            self._on_close()
            return
        self._render()
        self.root.after(40, self._schedule_render)  # ~25 FPS suaves

    def _render(self) -> None:
        with self._lock:
            state = self.latest_state

        c = self.canvas
        c.delete("all")
        w = max(360, c.winfo_width())
        h = max(320, c.winfo_height())

        if not state or state.get("status") == "idle":
            self.badge_lbl.config(text="AGUARDANDO PLAY", fg="#94A3B8", bg="#1E2534")
            msg = (
                "Servidor da IA ativo • Pressione Play no editor"
                if self._connected
                else "Conectando ao servidor da IA..."
            )
            self.sub_lbl.config(text=msg)
            self.dist_lbl.config(text="Progresso: 0%")
            c.create_text(
                w / 2,
                h / 2 - 12,
                text="Nenhuma simulação ativa",
                fill=TEXT_MAIN,
                font=("Segoe UI", 12, "bold"),
            )
            c.create_text(
                w / 2,
                h / 2 + 14,
                text="Ao clicar em Play, a rede neural da 1ª IA\naparecerá aqui em tempo real.",
                fill=TEXT_MUTED,
                font=("Segoe UI", 9),
                justify="center",
            )
            return

        mode = state.get("mode", "train")
        gen = state.get("generation", 1)
        agent_name = state.get("agent_name", "IA #1")
        agent_color = state.get("agent_color", [79, 172, 254])
        alive = state.get("alive", True)
        progress = state.get("progress_pct", 0)
        net = state.get("network")

        hex_agent = rgb_to_hex(agent_color)
        if mode == "solo":
            badge_text = "MODO SOLO"
            sub_text = f"Monitorando: {agent_name} (IA Treinada) • {'Ativa' if alive else 'Reiniciando'}"
        else:
            badge_text = f"GERAÇÃO {gen}"
            sub_text = f"Monitorando: {agent_name} (1ª da geração) • {'Viva' if alive else 'Eliminada'}"

        self.badge_lbl.config(text=badge_text, fg=BG, bg=hex_agent)
        self.sub_lbl.config(text=sub_text)
        self.dist_lbl.config(text=f"Progresso: {progress}%")

        if not net:
            return

        inputs = net.get("inputs", [])
        hidden = net.get("hidden", [])
        outputs = net.get("outputs", [])
        w1 = net.get("w1", [])
        w2 = net.get("w2", [])
        in_labels = net.get("input_labels", [])
        out_labels = net.get("output_labels", ["PULAR", "AGACHAR"])

        # Coordenadas das 3 colunas
        x_in = 108
        x_hid = w * 0.54
        x_out = w - 92
        pad_y = 38

        def layer_positions(n: int, x: float):
            if n <= 1:
                return [(x, h / 2)]
            span = h - pad_y * 2
            step = span / (n - 1)
            return [(x, pad_y + i * step) for i in range(n)]

        pos_in = layer_positions(len(inputs), x_in)
        pos_hid = layer_positions(len(hidden), x_hid)
        pos_out = layer_positions(len(outputs), x_out)

        # Títulos sutis das colunas
        c.create_text(x_in, 16, text="ENTRADAS (RAYCAST)", fill=TEXT_MUTED, font=("Segoe UI", 7, "bold"))
        c.create_text(x_hid, 16, text="OCULTA", fill=TEXT_MUTED, font=("Segoe UI", 7, "bold"))
        c.create_text(x_out, 16, text="AÇÕES", fill=TEXT_MUTED, font=("Segoe UI", 7, "bold"))

        # Sinapses Entrada -> Oculta
        for i, (x1, y1) in enumerate(pos_in):
            if i >= len(w1):
                continue
            for j, (x2, y2) in enumerate(pos_hid):
                if j >= len(w1[i]):
                    continue
                weight = w1[i][j]
                mag = min(1.0, abs(weight) / 1.8)
                if mag < 0.12:
                    continue
                signal = abs(inputs[i]) * mag
                base_col = POS_COLOR if weight >= 0 else NEG_COLOR
                col = lerp_color((24, 30, 44), base_col, 0.25 + 0.75 * min(1.0, signal))
                width = 1.0 + 1.8 * mag
                c.create_line(x1, y1, x2, y2, fill=col, width=width)

        # Sinapses Oculta -> Saída
        for j, (x1, y1) in enumerate(pos_hid):
            if j >= len(w2):
                continue
            for k, (x2, y2) in enumerate(pos_out):
                if k >= len(w2[j]):
                    continue
                weight = w2[j][k]
                mag = min(1.0, abs(weight) / 1.8)
                if mag < 0.10:
                    continue
                signal = abs(hidden[j]) * mag
                base_col = POS_COLOR if weight >= 0 else NEG_COLOR
                col = lerp_color((24, 30, 44), base_col, 0.25 + 0.75 * min(1.0, signal))
                width = 1.0 + 2.2 * mag
                c.create_line(x1, y1, x2, y2, fill=col, width=width)

        # Nós de Entrada
        r_in = 10
        for i, (x, y) in enumerate(pos_in):
            val = max(0.0, min(1.0, float(inputs[i])))
            fill = lerp_color((24, 30, 44), agent_color, val)
            c.create_oval(x - r_in, y - r_in, x + r_in, y + r_in, fill=fill, outline="#475569", width=1.5)
            label = in_labels[i] if i < len(in_labels) else f"In {i+1}"
            c.create_text(x - 16, y, text=label, fill=TEXT_MUTED, font=("Segoe UI", 8), anchor="e")
            c.create_text(x, y, text=f"{val:.1f}", fill=TEXT_MAIN, font=("Segoe UI", 6, "bold"))

        # Nós da Camada Oculta
        r_hid = 11
        for j, (x, y) in enumerate(pos_hid):
            val = float(hidden[j])
            target = POS_COLOR if val >= 0 else NEG_COLOR
            fill = lerp_color((24, 30, 44), target, min(1.0, abs(val)))
            c.create_oval(x - r_hid, y - r_hid, x + r_hid, y + r_hid, fill=fill, outline="#475569", width=1.5)

        # Nós de Saída (PULAR / AGACHAR)
        r_out = 16
        jump_val = float(outputs[0]) if len(outputs) > 0 else 0.0
        crouch_val = float(outputs[1]) if len(outputs) > 1 else 0.0
        active_idx = -1
        if jump_val > 0.55 and jump_val >= crouch_val:
            active_idx = 0
        elif crouch_val > 0.55 and crouch_val > jump_val:
            active_idx = 1

        for k, (x, y) in enumerate(pos_out):
            val = float(outputs[k])
            is_on = (k == active_idx) and alive
            fill = ACTIVE_OUT if is_on else lerp_color((24, 30, 44), (100, 116, 139), val)
            outline = "#34D399" if is_on else "#475569"
            c.create_oval(x - r_out, y - r_out, x + r_out, y + r_out, fill=fill, outline=outline, width=2)
            c.create_text(x, y, text=f"{int(val * 100)}%", fill=TEXT_MAIN, font=("Segoe UI", 7, "bold"))
            label = out_labels[k] if k < len(out_labels) else f"Out {k}"
            c.create_text(
                x + 24,
                y,
                text=label,
                fill="#34D399" if is_on else TEXT_MAIN,
                font=("Segoe UI", 9, "bold"),
                anchor="w",
            )

    def _on_close(self) -> None:
        self._running = False
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 50571
    app = BrainViewerApp(port=port)
    app.run()


if __name__ == "__main__":
    main()
