"""
NeuroRunner — Editor Sandbox + Simulação Evolutiva em Tempo Real (Pygame).
Estilo dark limpo para apresentação escolar.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from ai_engine import AGENT_PALETTE, NeuralNetwork, PopulationManager, SoloAdapter
from ai_server import AITelemetryServer


# Dimensões e tema "Dark Limpo"
WIN_W, WIN_H = 1200, 680
TOP_BAR_H = 58
INV_BAR_H = 104
TILE = 48
GROUND_Y = WIN_H - INV_BAR_H - TILE  # 528 -> chão ocupa 528..576
GRID_ROWS = 7  # 7 linhas editáveis acima do chão

# Paleta Dark Minimalista
C_BG = (13, 16, 23)
C_PANEL = (21, 26, 36)
C_PANEL_ALT = (28, 35, 49)
C_BORDER = (42, 51, 71)
C_GRID = (27, 34, 48)
C_TEXT = (230, 237, 243)
C_MUTED = (139, 148, 158)
C_PLAY = (35, 165, 90)
C_PLAY_HOVER = (46, 190, 108)
C_STOP = (218, 54, 51)
C_STOP_HOVER = (239, 71, 68)
C_ACCENT = (56, 189, 248)
C_SOLO = (167, 139, 250)

# Física do Runner
MOVE_SPEED = 265.0
GRAVITY = 1720.0
JUMP_VEL = -595.0
STAND_W, STAND_H = 28, 50
CROUCH_W, CROUCH_H = 34, 26
SPAWN_COL = 2
MIN_MAP_COLS = 16
DEFAULT_MAP_COLS = 24
CHUNK_COLS = 6
MAX_RAY_DIST = 260.0
SHORT_RAY_DIST = 110.0

# Itens do inventário
INVENTORY_ITEMS = [
    {"id": "spike_up", "label": "Espinho ↑", "hint": "Pular"},
    {"id": "spike_left", "label": "Espinho ←", "hint": "Lateral"},
    {"id": "crouch_beam", "label": "Barreira", "hint": "Agachar"},
    {"id": "spike_down", "label": "Espinho ↓", "hint": "Teto"},
    {"id": "erase", "label": "Borracha", "hint": "Remover"},
]


@dataclass
class Agent:
    idx: int
    name: str
    color: Tuple[int, int, int]
    brain: NeuralNetwork
    spawn_delay: float
    x: float = 0.0
    y: float = 0.0
    vy: float = 0.0
    spawned: bool = False
    alive: bool = True
    finished: bool = False
    crouching: bool = False
    on_ground: bool = True
    anim_t: float = 0.0
    death_fade: float = 0.0
    max_x: float = 0.0
    last_rays: List[Tuple[Tuple[float, float], Tuple[float, float], bool]] = None

    def __post_init__(self):
        if self.last_rays is None:
            self.last_rays = []

    def rect(self) -> pygame.Rect:
        w = CROUCH_W if self.crouching else STAND_W
        h = CROUCH_H if self.crouching else STAND_H
        return pygame.Rect(int(self.x - w / 2), int(self.y - h), w, h)


def obstacle_hitbox(col: int, row: int, kind: str) -> pygame.Rect:
    """Retorna a hitbox exata de cada obstáculo em coordenadas do mundo."""
    x = col * TILE
    y = GROUND_Y - (row + 1) * TILE
    if kind == "spike_up":
        return pygame.Rect(x + 8, y + 12, TILE - 16, TILE - 12)
    if kind == "spike_left":
        return pygame.Rect(x + 8, y + 6, TILE - 12, TILE - 12)
    if kind == "spike_down":
        # Estende levemente para baixo na linha 1 para forçar agachar
        return pygame.Rect(x + 6, y, TILE - 12, TILE - 6)
    if kind == "crouch_beam":
        # Barreira de teto com margem inferior limpa (player em pé bate, agachado passa)
        return pygame.Rect(x + 2, y + 4, TILE - 4, TILE - 4)
    return pygame.Rect(x, y, TILE, TILE)


def ray_aabb_distance(
    ox: float, oy: float, dx: float, dy: float, max_dist: float, rect: pygame.Rect
) -> Optional[float]:
    """Interseção exata raio-retângulo (slab method)."""
    tmin = 0.0
    tmax = max_dist

    if abs(dx) < 1e-8:
        if ox < rect.left or ox > rect.right:
            return None
    else:
        inv_d = 1.0 / dx
        t1 = (rect.left - ox) * inv_d
        t2 = (rect.right - ox) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None

    if abs(dy) < 1e-8:
        if oy < rect.top or oy > rect.bottom:
            return None
    else:
        inv_d = 1.0 / dy
        t1 = (rect.top - oy) * inv_d
        t2 = (rect.bottom - oy) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None

    return tmin if tmin >= 0.0 else None


class NeuroRunnerApp:
    def __init__(self, server: AITelemetryServer, base_dir: str, resource_dir: Optional[str] = None):
        self.server = server
        self.base_dir = base_dir
        res_dir = resource_dir or base_dir
        self.assets_dir = os.path.join(res_dir, "assets")
        self.saved_dir = os.path.join(base_dir, "saved_ais")

        pygame.init()
        pygame.display.set_caption("NeuroRunner — IA Evolutiva")
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.clock = pygame.time.Clock()

        # Tipografia limpa
        self.font_sm = pygame.font.SysFont("segoeui,arial,dejavusans", 13)
        self.font_md = pygame.font.SysFont("segoeui,arial,dejavusans", 15, bold=True)
        self.font_lg = pygame.font.SysFont("segoeui,arial,dejavusans", 22, bold=True)
        self.font_xs = pygame.font.SysFont("segoeui,arial,dejavusans", 11)

        # Carregar sprites PNG
        self.sprites: Dict[str, pygame.Surface] = {}
        self.tinted_cache: Dict[Tuple[str, Tuple[int, int, int]], pygame.Surface] = {}
        self._load_assets()

        # Estado do Mapa (limpo por padrão: chão, player no início, bandeira no final)
        self.map_cols = DEFAULT_MAP_COLS
        self.obstacles: Dict[Tuple[int, int], str] = {}
        self.camera_x = 0.0
        self.selected_tool: Optional[str] = None

        # Estado de Execução
        # modes: "sandbox", "playing", "victory"
        self.state = "sandbox"
        self.solo_mode = False
        self.solo_adapter: Optional[SoloAdapter] = None
        self.pop = PopulationManager(size=10)
        self.agents: List[Agent] = []
        self.sim_time = 0.0
        self.sim_speed = 1  # 1x ou 2x
        self.winner_agent: Optional[Agent] = None
        self.winner_saved = False

        # Hover na bandeira de chegada
        self.flag_controls_visible = False
        self.flag_anim_t = 0.0

        # Toast discreto
        self.toast_text = ""
        self.toast_timer = 0.0

        # Telemetria throttled (~25Hz)
        self._last_telemetry = 0.0

        # Retângulos de UI
        self.btn_play = pygame.Rect(18, 12, 96, 34)
        self.btn_stop = pygame.Rect(122, 12, 92, 34)
        self.btn_speed = pygame.Rect(WIN_W - 220, 12, 74, 34)
        self.btn_load = pygame.Rect(WIN_W - 136, 12, 118, 34)
        self.btn_clear = pygame.Rect(WIN_W - 116, WIN_H - INV_BAR_H + 34, 96, 36)

        self._send_idle_telemetry()

    def _load_assets(self) -> None:
        files = [
            "player_idle.png",
            "player_run_0.png",
            "player_run_1.png",
            "player_run_2.png",
            "player_run_3.png",
            "player_jump.png",
            "player_crouch_0.png",
            "player_crouch_1.png",
            "spike_up.png",
            "spike_left.png",
            "spike_down.png",
            "crouch_beam.png",
            "ground_tile.png",
            "flag_0.png",
            "flag_1.png",
        ]
        for fname in files:
            key = fname.replace(".png", "")
            path = os.path.join(self.assets_dir, fname)
            self.sprites[key] = pygame.image.load(path).convert_alpha()

    def _get_tinted_player(self, key: str, color: Tuple[int, int, int]) -> pygame.Surface:
        cache_key = (key, color)
        if cache_key not in self.tinted_cache:
            surf = self.sprites[key].copy()
            surf.fill((color[0], color[1], color[2], 255), special_flags=pygame.BLEND_RGBA_MULT)
            self.tinted_cache[cache_key] = surf
        return self.tinted_cache[cache_key]

    @property
    def finish_col(self) -> int:
        return self.map_cols - 2

    @property
    def finish_x(self) -> float:
        return self.finish_col * TILE + TILE * 0.5

    @property
    def max_camera_x(self) -> float:
        return max(0.0, self.map_cols * TILE - WIN_W + 64)

    def _show_toast(self, text: str, duration: float = 2.6) -> None:
        self.toast_text = text
        self.toast_timer = duration

    def _send_idle_telemetry(self) -> None:
        self.server.broadcast({"status": "idle"})

    def _send_brain_telemetry(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_telemetry) < 0.04:
            return
        self._last_telemetry = now
        if not self.agents:
            return
        # Sempre monitora a 1ª IA spawnada (índice 0) da geração atual
        tracked = self.agents[0]
        start_x = SPAWN_COL * TILE + TILE * 0.5
        span = max(1.0, self.finish_x - start_x)
        pct = int(max(0.0, min(100.0, ((tracked.max_x - start_x) / span) * 100.0)))
        self.server.broadcast({
            "status": "running",
            "mode": "solo" if self.solo_mode else "train",
            "generation": self.pop.generation if not self.solo_mode else self.solo_adapter.attempts,
            "agent_name": f"IA #{tracked.idx + 1} ({tracked.name})",
            "agent_color": list(tracked.color),
            "alive": tracked.alive,
            "progress_pct": pct,
            "network": tracked.brain.to_telemetry_dict(),
        })

    # -------------------- CONTROLES DE SIMULAÇÃO --------------------

    def _start_play(self) -> None:
        self.selected_tool = None
        self.state = "playing"
        self.winner_agent = None
        self.winner_saved = False
        self.camera_x = 0.0

        if self.solo_mode and self.solo_adapter is not None:
            self.solo_adapter.reset_map_progress()
            self._spawn_solo_agent(self.solo_adapter.current_brain)
        else:
            self.pop.reset()
            self._spawn_generation()
        self._send_brain_telemetry(force=True)

    def _stop_play(self) -> None:
        self.state = "sandbox"
        self.agents.clear()
        self.camera_x = min(self.camera_x, self.max_camera_x)
        self._send_idle_telemetry()

    def _spawn_generation(self) -> None:
        self.sim_time = 0.0
        self.agents = []
        start_x = SPAWN_COL * TILE + TILE * 0.5
        for i in range(self.pop.size):
            name, color = AGENT_PALETTE[i % len(AGENT_PALETTE)]
            self.agents.append(
                Agent(
                    idx=i,
                    name=name,
                    color=color,
                    brain=self.pop.brains[i],
                    spawn_delay=i * 0.22,  # Spawn escalonado para todos ficarem visíveis
                    x=start_x,
                    y=float(GROUND_Y),
                    max_x=start_x,
                )
            )
        # Dispara 1º agente imediatamente
        self.agents[0].spawned = True

    def _spawn_solo_agent(self, brain: NeuralNetwork) -> None:
        self.sim_time = 0.0
        start_x = SPAWN_COL * TILE + TILE * 0.5
        self.agents = [
            Agent(
                idx=0,
                name="Solo",
                color=C_SOLO,
                brain=brain,
                spawn_delay=0.0,
                x=start_x,
                y=float(GROUND_Y),
                spawned=True,
                max_x=start_x,
            )
        ]

    def _compute_raycasts(self, agent: Agent, obs_rects: List[pygame.Rect]) -> np.ndarray:
        """Calcula os 5 raycasts reais de distância + 2 estados do corpo."""
        front_x = agent.x + (STAND_W * 0.5)
        cy = agent.y - (CROUCH_H * 0.5 if agent.crouching else STAND_H * 0.5)

        # (origem_x, origem_y, dir_x, dir_y, max_dist)
        ray_specs = [
            (front_x, GROUND_Y - 14.0, 1.0, 0.0, MAX_RAY_DIST),         # 0: Ray Baixo (chão)
            (front_x, GROUND_Y - 46.0, 1.0, 0.0, MAX_RAY_DIST),         # 1: Ray Cabeça (agachar)
            (front_x, cy, 0.92, 0.39, MAX_RAY_DIST),                    # 2: Diag. Baixo
            (front_x, cy, 0.92, -0.39, MAX_RAY_DIST),                   # 3: Diag. Cima
            (front_x, cy, 1.0, 0.0, SHORT_RAY_DIST),                    # 4: Ray Curto (emergência)
        ]

        # Filtra obstáculos à frente do jogador dentro do alcance
        nearby = [r for r in obs_rects if r.right >= front_x - 8 and r.left <= front_x + MAX_RAY_DIST + 12]

        values = []
        visual_rays = []
        for ox, oy, dx, dy, max_d in ray_specs:
            best_d = max_d
            hit = False
            for r in nearby:
                d = ray_aabb_distance(ox, oy, dx, dy, best_d, r)
                if d is not None and d < best_d:
                    best_d = d
                    hit = True
            # 1.0 = muito próximo, 0.0 = caminho livre
            proximity = 1.0 - (best_d / max_d)
            values.append(proximity)
            visual_rays.append(((ox, oy), (ox + dx * best_d, oy + dy * best_d), hit))

        agent.last_rays = visual_rays

        on_ground = 1.0 if agent.on_ground else 0.0
        height_norm = max(0.0, min(1.0, (GROUND_Y - agent.y) / 110.0))
        values.extend([on_ground, height_norm])
        return np.array(values, dtype=np.float64)

    def _update_simulation(self, dt: float) -> None:
        self.sim_time += dt
        obs_rects = [obstacle_hitbox(c, r, k) for (c, r), k in self.obstacles.items()]

        alive_count = 0
        lead_x = SPAWN_COL * TILE

        for ag in self.agents:
            if not ag.spawned:
                if self.sim_time >= ag.spawn_delay:
                    ag.spawned = True
                else:
                    alive_count += 1
                    continue

            if not ag.alive:
                ag.death_fade = max(0.0, ag.death_fade - dt * 2.5)
                continue

            alive_count += 1
            ag.anim_t += dt

            # 1. Sensores Raycast -> Rede Neural Real -> Decisão (Pular / Agachar)
            inputs = self._compute_raycasts(ag, obs_rects)
            want_jump, want_crouch = ag.brain.decide(inputs)

            if want_jump and ag.on_ground:
                ag.vy = JUMP_VEL
                ag.on_ground = False
                ag.crouching = False
            elif ag.on_ground:
                ag.crouching = want_crouch
            else:
                # No ar pode iniciar agachar para aterrissar já baixo
                ag.crouching = want_crouch

            # 2. Física horizontal (mesma velocidade para todos) e vertical
            ag.x += MOVE_SPEED * dt
            ag.vy += GRAVITY * dt
            ag.y += ag.vy * dt

            if ag.y >= GROUND_Y:
                ag.y = float(GROUND_Y)
                ag.vy = 0.0
                ag.on_ground = True

            if ag.x > ag.max_x:
                ag.max_x = ag.x
            if ag.x > lead_x:
                lead_x = ag.x

            # 3. Colisão com obstáculos
            a_rect = ag.rect()
            for o_rect in obs_rects:
                if a_rect.colliderect(o_rect):
                    ag.alive = False
                    ag.death_fade = 1.0
                    break

            # 4. Linha de chegada — termina quando o 1º player chega!
            if ag.alive and ag.x >= self.finish_x:
                ag.finished = True
                self.winner_agent = ag
                self.state = "victory"
                self._send_brain_telemetry(force=True)
                return

        # Câmera acompanha suavemente o líder vivo
        target_cam = max(0.0, min(self.max_camera_x, lead_x - WIN_W * 0.35))
        self.camera_x += (target_cam - self.camera_x) * min(1.0, dt * 6.5)

        # Telemetria da 1ª IA para a janela do Cérebro
        self._send_brain_telemetry()

        # Fim da rodada quando todos morrerem
        if alive_count == 0:
            if self.solo_mode and self.solo_adapter is not None:
                # Modo Solo: reaprende sozinha sem gerar 10 agentes
                next_brain = self.solo_adapter.on_fail(self.agents[0].max_x)
                self._spawn_solo_agent(next_brain)
                self._send_brain_telemetry(force=True)
            else:
                # Evolução genética real para a próxima geração
                scores = [ag.max_x for ag in self.agents]
                self.pop.evolve(scores)
                self._spawn_generation()
                self._send_brain_telemetry(force=True)

    # -------------------- SALVAR / CARREGAR IA --------------------

    def _save_winner_ai(self) -> None:
        if self.winner_agent is None:
            return
        gen = self.pop.generation if not self.solo_mode else 1
        path = self.winner_agent.brain.save(self.saved_dir, generation=gen)
        self.winner_saved = True
        self._show_toast(f"IA salva em saved_ais/{os.path.basename(path)}")

    def _load_latest_saved_ai(self) -> None:
        if not os.path.isdir(self.saved_dir):
            self._show_toast("Nenhuma IA salva encontrada ainda.")
            return
        files = sorted(
            [f for f in os.listdir(self.saved_dir) if f.endswith(".json")],
            reverse=True,
        )
        if not files:
            self._show_toast("Nenhuma IA salva encontrada ainda.")
            return
        path = os.path.join(self.saved_dir, files[0])
        try:
            net, gen = NeuralNetwork.load(path)
            self.solo_mode = True
            self.solo_adapter = SoloAdapter(net)
            self._show_toast(f"IA carregada ({files[0]}) — Modo Solo ativo")
        except Exception:
            self._show_toast("Erro ao carregar arquivo da IA.")

    # -------------------- EXPANSÃO / REDUÇÃO DO MAPA --------------------

    def _expand_map(self) -> None:
        self.map_cols += CHUNK_COLS
        # Move suavemente a câmera para mostrar a nova área
        self.camera_x = min(self.max_camera_x, self.camera_x + CHUNK_COLS * TILE * 0.65)
        self._show_toast(f"Mapa expandido (+{CHUNK_COLS} blocos)")

    def _shrink_map(self) -> None:
        if self.map_cols <= MIN_MAP_COLS:
            self._show_toast("Tamanho mínimo do mapa atingido.")
            return
        self.map_cols = max(MIN_MAP_COLS, self.map_cols - CHUNK_COLS)
        # Remove obstáculos que ficaram após a nova bandeira
        to_del = [pos for pos in self.obstacles if pos[0] >= self.finish_col]
        for pos in to_del:
            del self.obstacles[pos]
        self.camera_x = min(self.camera_x, self.max_camera_x)
        self._show_toast(f"Mapa reduzido (-{CHUNK_COLS} blocos)")

    def _flag_buttons(self) -> Tuple[pygame.Rect, pygame.Rect, pygame.Rect]:
        """Retorna (hit_zone_bandeira, btn_mais, btn_menos) em coordenadas de tela."""
        fx = int(self.finish_col * TILE - self.camera_x)
        fy = GROUND_Y - 96
        btn_plus = pygame.Rect(fx + 6, fy - 42, 34, 34)
        btn_minus = pygame.Rect(fx - 34, fy - 42, 34, 34)
        hover_zone = pygame.Rect(fx - 46, fy - 52, 108, 152)
        return hover_zone, btn_plus, btn_minus

    # -------------------- EVENTOS --------------------

    def _handle_events(self) -> bool:
        mouse_pos = pygame.mouse.get_pos()

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False

            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    self.selected_tool = None
                elif ev.key == pygame.K_SPACE and self.state != "victory":
                    if self.state == "sandbox":
                        self._start_play()
                    else:
                        self._stop_play()

            if ev.type == pygame.MOUSEWHEEL and self.state == "sandbox":
                self.camera_x = max(0.0, min(self.max_camera_x, self.camera_x - ev.y * 72))

            if ev.type == pygame.MOUSEBUTTONDOWN:
                if self.state == "victory":
                    self._handle_victory_click(mouse_pos)
                    continue

                if ev.button == 1:
                    # Barra superior
                    if self.btn_play.collidepoint(mouse_pos):
                        if self.state == "sandbox":
                            self._start_play()
                        continue
                    if self.btn_stop.collidepoint(mouse_pos):
                        if self.state == "playing":
                            self._stop_play()
                        elif self.solo_mode:
                            # Permite sair do modo solo voltando ao treino normal
                            self.solo_mode = False
                            self.solo_adapter = None
                            self._show_toast("Modo Treino (10 IAs) reativado.")
                        continue
                    if self.btn_speed.collidepoint(mouse_pos):
                        self.sim_speed = 2 if self.sim_speed == 1 else 1
                        continue
                    if self.state == "sandbox" and self.btn_load.collidepoint(mouse_pos):
                        self._load_latest_saved_ai()
                        continue

                    if self.state == "sandbox":
                        # Botões + / - na bandeira
                        hover_zone, btn_plus, btn_minus = self._flag_buttons()
                        if self.flag_controls_visible:
                            if btn_plus.collidepoint(mouse_pos):
                                self._expand_map()
                                continue
                            if btn_minus.collidepoint(mouse_pos):
                                self._shrink_map()
                                continue

                        # Botão limpar mapa
                        if self.btn_clear.collidepoint(mouse_pos):
                            self.obstacles.clear()
                            self._show_toast("Obstáculos removidos.")
                            continue

                        # Inventário inferior
                        if mouse_pos[1] >= WIN_H - INV_BAR_H:
                            self._handle_inventory_click(mouse_pos)
                            continue

                        # Colocar obstáculo no grid
                        if self.selected_tool and TOP_BAR_H < mouse_pos[1] < GROUND_Y:
                            self._place_at_mouse(mouse_pos, erase=(self.selected_tool == "erase"))

                elif ev.button == 3 and self.state == "sandbox":
                    if TOP_BAR_H < mouse_pos[1] < GROUND_Y:
                        self._place_at_mouse(mouse_pos, erase=True)

        # Arrastar para pintar/apagar no sandbox
        if self.state == "sandbox":
            buttons = pygame.mouse.get_pressed()
            if TOP_BAR_H < mouse_pos[1] < GROUND_Y:
                hover_zone, _, _ = self._flag_buttons()
                self.flag_controls_visible = hover_zone.collidepoint(mouse_pos)
                if not self.flag_controls_visible:
                    if buttons[0] and self.selected_tool:
                        self._place_at_mouse(mouse_pos, erase=(self.selected_tool == "erase"))
                    elif buttons[2]:
                        self._place_at_mouse(mouse_pos, erase=True)
            else:
                self.flag_controls_visible = False

            # Pan de câmera por teclado no sandbox
            keys = pygame.key.get_pressed()
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                self.camera_x = min(self.max_camera_x, self.camera_x + 8)
            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                self.camera_x = max(0.0, self.camera_x - 8)

        return True

    def _inventory_rects(self) -> List[Tuple[dict, pygame.Rect]]:
        card_w, card_h = 114, 72
        gap = 12
        total_w = len(INVENTORY_ITEMS) * card_w + (len(INVENTORY_ITEMS) - 1) * gap
        start_x = (WIN_W - total_w) // 2 - 40
        y = WIN_H - INV_BAR_H + 16
        return [
            (item, pygame.Rect(start_x + i * (card_w + gap), y, card_w, card_h))
            for i, item in enumerate(INVENTORY_ITEMS)
        ]

    def _handle_inventory_click(self, pos: Tuple[int, int]) -> None:
        for item, rect in self._inventory_rects():
            if rect.collidepoint(pos):
                if self.selected_tool == item["id"]:
                    self.selected_tool = None
                else:
                    self.selected_tool = item["id"]
                return

    def _place_at_mouse(self, pos: Tuple[int, int], erase: bool = False) -> None:
        world_x = pos[0] + self.camera_x
        col = int(world_x // TILE)
        row = int((GROUND_Y - pos[1]) // TILE)
        if row < 0 or row >= GRID_ROWS:
            return
        # Protege área de spawn e bandeira de chegada
        if col <= SPAWN_COL + 1 or col >= self.finish_col:
            return
        if erase:
            self.obstacles.pop((col, row), None)
        elif self.selected_tool:
            self.obstacles[(col, row)] = self.selected_tool

    def _victory_modal_rects(self) -> Tuple[pygame.Rect, pygame.Rect, pygame.Rect, pygame.Rect]:
        box = pygame.Rect(WIN_W // 2 - 230, WIN_H // 2 - 150, 460, 290)
        b_solo = pygame.Rect(box.x + 36, box.y + 116, box.w - 72, 44)
        b_save = pygame.Rect(box.x + 36, box.y + 172, box.w - 72, 42)
        b_back = pygame.Rect(box.x + 36, box.y + 226, box.w - 72, 42)
        return box, b_solo, b_save, b_back

    def _handle_victory_click(self, pos: Tuple[int, int]) -> None:
        _, b_solo, b_save, b_back = self._victory_modal_rects()
        if b_solo.collidepoint(pos) and self.winner_agent is not None:
            # Opção 1: Reabrir sandbox para editar terreno e testar essa IA solo
            self.solo_mode = True
            self.solo_adapter = SoloAdapter(self.winner_agent.brain)
            self.state = "sandbox"
            self.agents.clear()
            self._send_idle_telemetry()
            self._show_toast("Modo Solo: edite o terreno e clique em Play!")
        elif b_save.collidepoint(pos):
            # Opção 2: Salvar IA
            self._save_winner_ai()
        elif b_back.collidepoint(pos):
            # Opção 3: Voltar ao sandbox normal
            self.solo_mode = False
            self.solo_adapter = None
            self.state = "sandbox"
            self.agents.clear()
            self._send_idle_telemetry()

    # -------------------- RENDERIZAÇÃO --------------------

    def _draw_top_bar(self) -> None:
        pygame.draw.rect(self.screen, C_PANEL, (0, 0, WIN_W, TOP_BAR_H))
        pygame.draw.line(self.screen, C_BORDER, (0, TOP_BAR_H), (WIN_W, TOP_BAR_H), 1)

        mouse_pos = pygame.mouse.get_pos()

        # Botão Play
        play_col = C_PLAY_HOVER if self.btn_play.collidepoint(mouse_pos) and self.state == "sandbox" else C_PLAY
        if self.state == "playing":
            play_col = (28, 72, 52)
        pygame.draw.rect(self.screen, play_col, self.btn_play, border_radius=8)
        # Ícone triângulo Play
        px, py = self.btn_play.x + 18, self.btn_play.centery
        pygame.draw.polygon(self.screen, C_TEXT, [(px, py - 6), (px, py + 6), (px + 10, py)])
        lbl = self.font_md.render("Play", True, C_TEXT)
        self.screen.blit(lbl, (px + 18, py - lbl.get_height() // 2))

        # Botão Stop
        stop_active = self.state == "playing" or self.solo_mode
        stop_col = C_STOP_HOVER if self.btn_stop.collidepoint(mouse_pos) and stop_active else (C_STOP if self.state == "playing" else C_PANEL_ALT)
        pygame.draw.rect(self.screen, stop_col, self.btn_stop, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, self.btn_stop, width=1, border_radius=8)
        sx, sy = self.btn_stop.x + 18, self.btn_stop.centery
        pygame.draw.rect(self.screen, C_TEXT if stop_active else C_MUTED, (sx, sy - 5, 10, 10), border_radius=2)
        lbl_s = self.font_md.render("Stop", True, C_TEXT if stop_active else C_MUTED)
        self.screen.blit(lbl_s, (sx + 18, sy - lbl_s.get_height() // 2))

        # Badge de estado / geração no centro
        if self.state == "playing":
            if self.solo_mode and self.solo_adapter:
                badge_txt = f"MODO SOLO  •  Tentativa {self.solo_adapter.attempts}"
                badge_col = C_SOLO
            else:
                alive = sum(1 for a in self.agents if a.alive)
                start_x = SPAWN_COL * TILE + TILE * 0.5
                best_x = max([a.max_x for a in self.agents] + [start_x])
                pct = int(max(0, min(100, (best_x - start_x) / max(1, self.finish_x - start_x) * 100)))
                badge_txt = f"GERAÇÃO {self.pop.generation}   •   Vivos: {alive}/10   •   Melhor: {pct}%"
                badge_col = C_ACCENT
        elif self.solo_mode:
            badge_txt = "SANDBOX (IA SOLO CARREGADA)  •  Edite o terreno e clique em Play"
            badge_col = C_SOLO
        else:
            badge_txt = "SANDBOX  •  Clique em um item abaixo para ativar o grid"
            badge_col = C_MUTED

        b_surf = self.font_md.render(badge_txt, True, badge_col)
        self.screen.blit(b_surf, (240, TOP_BAR_H // 2 - b_surf.get_height() // 2))

        # Botão Velocidade (1x / 2x)
        pygame.draw.rect(self.screen, C_PANEL_ALT, self.btn_speed, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, self.btn_speed, width=1, border_radius=8)
        sp_txt = self.font_md.render(f"{self.sim_speed}x", True, C_ACCENT if self.sim_speed > 1 else C_TEXT)
        self.screen.blit(sp_txt, sp_txt.get_rect(center=self.btn_speed.center))

        # Botão Carregar IA (visível no sandbox)
        if self.state == "sandbox":
            hov = self.btn_load.collidepoint(mouse_pos)
            pygame.draw.rect(self.screen, (38, 47, 66) if hov else C_PANEL_ALT, self.btn_load, border_radius=8)
            pygame.draw.rect(self.screen, C_BORDER, self.btn_load, width=1, border_radius=8)
            ld_txt = self.font_sm.render("Carregar IA", True, C_TEXT)
            self.screen.blit(ld_txt, ld_txt.get_rect(center=self.btn_load.center))

    def _draw_world(self) -> None:
        # Área jogável
        play_rect = pygame.Rect(0, TOP_BAR_H, WIN_W, GROUND_Y + TILE - TOP_BAR_H)
        pygame.draw.rect(self.screen, C_BG, play_rect)

        # Grid aparece quando um objeto do inventário está selecionado no sandbox
        if self.state == "sandbox" and self.selected_tool is not None:
            first_col = int(self.camera_x // TILE)
            last_col = min(self.map_cols, first_col + (WIN_W // TILE) + 2)
            for c in range(first_col, last_col + 1):
                sx = int(c * TILE - self.camera_x)
                pygame.draw.line(self.screen, C_GRID, (sx, GROUND_Y - GRID_ROWS * TILE), (sx, GROUND_Y), 1)
            for r in range(GRID_ROWS + 1):
                sy = GROUND_Y - r * TILE
                pygame.draw.line(self.screen, C_GRID, (0, sy), (WIN_W, sy), 1)

        # Chão contínuo
        first_col = max(0, int(self.camera_x // TILE) - 1)
        last_col = min(self.map_cols + 2, first_col + (WIN_W // TILE) + 4)
        tile_img = self.sprites["ground_tile"]
        for c in range(first_col, last_col):
            sx = int(c * TILE - self.camera_x)
            self.screen.blit(tile_img, (sx, GROUND_Y))

        # Marcador sutil de Spawn no sandbox
        if self.state == "sandbox":
            sx = int(SPAWN_COL * TILE - self.camera_x)
            idle = self._get_tinted_player("player_idle", C_SOLO if self.solo_mode else AGENT_PALETTE[0][1])
            self.screen.blit(idle, (sx, GROUND_Y - idle.get_height()))

        # Bandeira de chegada (animada)
        flag_key = "flag_0" if int(self.flag_anim_t * 3.5) % 2 == 0 else "flag_1"
        fx = int(self.finish_col * TILE - self.camera_x)
        # Linha vertical discreta de chegada
        pygame.draw.line(self.screen, (22, 65, 52), (fx + 12, TOP_BAR_H + 10), (fx + 12, GROUND_Y), 2)
        self.screen.blit(self.sprites[flag_key], (fx, GROUND_Y - 96))

        # Botões + / - limpos ao passar o mouse na bandeira (Sandbox)
        if self.state == "sandbox" and self.flag_controls_visible:
            _, btn_plus, btn_minus = self._flag_buttons()
            mpos = pygame.mouse.get_pos()

            # Botão -
            col_m = (52, 62, 84) if btn_minus.collidepoint(mpos) else C_PANEL
            pygame.draw.rect(self.screen, col_m, btn_minus, border_radius=10)
            pygame.draw.rect(self.screen, C_BORDER, btn_minus, width=1, border_radius=10)
            t_m = self.font_lg.render("−", True, C_TEXT if self.map_cols > MIN_MAP_COLS else C_MUTED)
            self.screen.blit(t_m, t_m.get_rect(center=btn_minus.center))

            # Botão +
            col_p = (26, 98, 72) if btn_plus.collidepoint(mpos) else C_PANEL
            pygame.draw.rect(self.screen, col_p, btn_plus, border_radius=10)
            pygame.draw.rect(self.screen, (46, 160, 110), btn_plus, width=1, border_radius=10)
            t_p = self.font_lg.render("+", True, (52, 211, 153))
            self.screen.blit(t_p, t_p.get_rect(center=btn_plus.center))

        # Obstáculos colocados
        for (c, r), kind in self.obstacles.items():
            sx = int(c * TILE - self.camera_x)
            if sx < -TILE or sx > WIN_W + TILE:
                continue
            sy = GROUND_Y - (r + 1) * TILE
            self.screen.blit(self.sprites[kind], (sx, sy))

        # Prévia translúcida sob o cursor no Sandbox
        if self.state == "sandbox" and self.selected_tool:
            mx, my = pygame.mouse.get_pos()
            if TOP_BAR_H < my < GROUND_Y and not self.flag_controls_visible:
                col = int((mx + self.camera_x) // TILE)
                row = int((GROUND_Y - my) // TILE)
                if 0 <= row < GRID_ROWS and SPAWN_COL + 1 < col < self.finish_col:
                    sx = int(col * TILE - self.camera_x)
                    sy = GROUND_Y - (row + 1) * TILE
                    if self.selected_tool == "erase":
                        pygame.draw.rect(self.screen, (239, 68, 68), (sx + 2, sy + 2, TILE - 4, TILE - 4), width=2, border_radius=6)
                    else:
                        ghost = self.sprites[self.selected_tool].copy()
                        ghost.set_alpha(140)
                        self.screen.blit(ghost, (sx, sy))

        # Agentes da IA (desenha de trás para frente para o #0 ficar nítido por cima)
        if self.state in ("playing", "victory"):
            for ag in reversed(self.agents):
                if not ag.spawned:
                    continue
                if not ag.alive and ag.death_fade <= 0.01:
                    continue

                # Raycasts visuais apenas na 1ª IA (monitorada pelo Cérebro)
                if ag.idx == 0 and ag.alive and ag.last_rays:
                    for (ox, oy), (ex, ey), hit in ag.last_rays:
                        p1 = (int(ox - self.camera_x), int(oy))
                        p2 = (int(ex - self.camera_x), int(ey))
                        ray_col = (244, 63, 94) if hit else (45, 65, 92)
                        pygame.draw.line(self.screen, ray_col, p1, p2, 1)
                        if hit:
                            pygame.draw.circle(self.screen, (251, 113, 133), p2, 3)

                # Seleciona frame da animação
                if not ag.on_ground:
                    key = "player_jump"
                elif ag.crouching:
                    key = f"player_crouch_{int(ag.anim_t * 8) % 2}"
                else:
                    key = f"player_run_{int(ag.anim_t * 12) % 4}"

                spr = self._get_tinted_player(key, ag.color)
                if not ag.alive:
                    spr = spr.copy()
                    spr.set_alpha(int(180 * ag.death_fade))

                draw_x = int(ag.x - self.camera_x - spr.get_width() / 2)
                draw_y = int(ag.y - spr.get_height())
                self.screen.blit(spr, (draw_x, draw_y))

                # Etiqueta sutil #1 na primeira IA para identificação na apresentação
                if ag.idx == 0 and ag.alive:
                    tag = self.font_xs.render("IA #1" if not self.solo_mode else "SOLO", True, ag.color)
                    self.screen.blit(tag, (int(ag.x - self.camera_x - tag.get_width() / 2), draw_y - 16))

        # Barra discreta de rolagem do mapa se maior que a tela
        if self.max_camera_x > 10:
            bar_y = GROUND_Y + TILE - 4
            view_ratio = WIN_W / (self.map_cols * TILE + 64)
            thumb_w = max(48, int(WIN_W * view_ratio))
            thumb_x = int((self.camera_x / self.max_camera_x) * (WIN_W - thumb_w))
            pygame.draw.rect(self.screen, (48, 60, 82), (thumb_x, bar_y, thumb_w, 4), border_radius=2)

    def _draw_inventory(self) -> None:
        bar_y = WIN_H - INV_BAR_H
        pygame.draw.rect(self.screen, C_PANEL, (0, bar_y, WIN_W, INV_BAR_H))
        pygame.draw.line(self.screen, C_BORDER, (0, bar_y), (WIN_W, bar_y), 1)

        mpos = pygame.mouse.get_pos()

        for item, rect in self._inventory_rects():
            selected = self.selected_tool == item["id"]
            hovered = rect.collidepoint(mpos) and self.state == "sandbox"
            bg = (30, 41, 62) if selected else ((28, 35, 49) if hovered else (17, 21, 30))
            border = C_ACCENT if selected else C_BORDER

            pygame.draw.rect(self.screen, bg, rect, border_radius=10)
            pygame.draw.rect(self.screen, border, rect, width=2 if selected else 1, border_radius=10)

            # Ícone do objeto
            if item["id"] == "erase":
                ex, ey = rect.centerx, rect.y + 24
                pygame.draw.line(self.screen, (244, 63, 94), (ex - 9, ey - 9), (ex + 9, ey + 9), 3)
                pygame.draw.line(self.screen, (244, 63, 94), (ex + 9, ey - 9), (ex - 9, ey + 9), 3)
            else:
                icon = pygame.transform.smoothscale(self.sprites[item["id"]], (30, 30))
                self.screen.blit(icon, (rect.centerx - 15, rect.y + 8))

            lbl = self.font_sm.render(item["label"], True, C_TEXT if selected else (203, 213, 225))
            self.screen.blit(lbl, (rect.centerx - lbl.get_width() // 2, rect.y + 40))

            hint = self.font_xs.render(item["hint"], True, C_MUTED)
            self.screen.blit(hint, (rect.centerx - hint.get_width() // 2, rect.y + 55))

        # Botão Limpar
        hov_c = self.btn_clear.collidepoint(mpos) and self.state == "sandbox"
        pygame.draw.rect(self.screen, (42, 32, 40) if hov_c else C_PANEL_ALT, self.btn_clear, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, self.btn_clear, width=1, border_radius=8)
        cl_txt = self.font_sm.render("Limpar", True, C_MUTED if self.state != "sandbox" else C_TEXT)
        self.screen.blit(cl_txt, cl_txt.get_rect(center=self.btn_clear.center))

        # Dica sutil à esquerda
        tip = "←/→ ou Scroll: mover mapa  •  Passe o mouse na bandeira para + / −"
        tip_s = self.font_xs.render(tip, True, C_MUTED)
        self.screen.blit(tip_s, (18, WIN_H - 18))

    def _draw_victory_modal(self) -> None:
        # Escurecimento translúcido
        overlay = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        overlay.fill((7, 10, 16, 195))
        self.screen.blit(overlay, (0, 0))

        box, b_solo, b_save, b_back = self._victory_modal_rects()
        pygame.draw.rect(self.screen, C_PANEL, box, border_radius=14)
        pygame.draw.rect(self.screen, C_BORDER, box, width=1, border_radius=14)

        title = self.font_lg.render("Linha de Chegada Alcançada!", True, (52, 211, 153))
        self.screen.blit(title, (box.centerx - title.get_width() // 2, box.y + 28))

        if self.winner_agent:
            if self.solo_mode:
                sub = "A IA Solo concluiu o percurso modificado!"
            else:
                sub = f"IA #{self.winner_agent.idx + 1} ({self.winner_agent.name}) venceu na Geração {self.pop.generation}"
        else:
            sub = "Percurso concluído!"
        sub_s = self.font_sm.render(sub, True, C_MUTED)
        self.screen.blit(sub_s, (box.centerx - sub_s.get_width() // 2, box.y + 66))

        mpos = pygame.mouse.get_pos()

        # Botão 1: Testar IA Solo (Editar Terreno)
        col1 = (46, 190, 108) if b_solo.collidepoint(mpos) else C_PLAY
        pygame.draw.rect(self.screen, col1, b_solo, border_radius=9)
        t1 = self.font_md.render("Testar IA Solo (Editar Terreno)", True, C_TEXT)
        self.screen.blit(t1, t1.get_rect(center=b_solo.center))

        # Botão 2: Salvar IA
        col2 = (44, 54, 76) if b_save.collidepoint(mpos) else C_PANEL_ALT
        pygame.draw.rect(self.screen, col2, b_save, border_radius=9)
        pygame.draw.rect(self.screen, C_BORDER, b_save, width=1, border_radius=9)
        save_label = "IA Salva ✓" if self.winner_saved else "Salvar IA"
        t2 = self.font_md.render(save_label, True, (52, 211, 153) if self.winner_saved else C_TEXT)
        self.screen.blit(t2, t2.get_rect(center=b_save.center))

        # Botão 3: Voltar ao Sandbox
        col3 = (34, 41, 56) if b_back.collidepoint(mpos) else (18, 22, 31)
        pygame.draw.rect(self.screen, col3, b_back, border_radius=9)
        pygame.draw.rect(self.screen, C_BORDER, b_back, width=1, border_radius=9)
        t3 = self.font_md.render("Voltar ao Sandbox", True, C_MUTED if not b_back.collidepoint(mpos) else C_TEXT)
        self.screen.blit(t3, t3.get_rect(center=b_back.center))

    def _draw_toast(self) -> None:
        if self.toast_timer <= 0 or not self.toast_text:
            return
        surf = self.font_sm.render(self.toast_text, True, C_TEXT)
        pad_x, pad_y = 16, 8
        rect = pygame.Rect(
            WIN_W // 2 - surf.get_width() // 2 - pad_x,
            TOP_BAR_H + 14,
            surf.get_width() + pad_x * 2,
            surf.get_height() + pad_y * 2,
        )
        pygame.draw.rect(self.screen, C_PANEL_ALT, rect, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, rect, width=1, border_radius=8)
        self.screen.blit(surf, surf.get_rect(center=rect.center))

    def run(self) -> None:
        running = True
        while running:
            dt = min(0.05, self.clock.tick(60) / 1000.0)
            self.flag_anim_t += dt
            if self.toast_timer > 0:
                self.toast_timer = max(0.0, self.toast_timer - dt)

            running = self._handle_events()
            if not running:
                break

            if self.state == "playing":
                for _ in range(self.sim_speed):
                    if self.state == "playing":
                        self._update_simulation(dt)

            self._draw_world()
            self._draw_top_bar()
            self._draw_inventory()
            if self.state == "victory":
                self._draw_victory_modal()
            self._draw_toast()

            pygame.display.flip()

        pygame.quit()
