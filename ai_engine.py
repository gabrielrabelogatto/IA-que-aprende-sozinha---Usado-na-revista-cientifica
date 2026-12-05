"""
Motor de IA Real — Rede Neural Feedforward (NumPy) + Algoritmo Genético.
Entradas: 7 sensores (5 raycasts de distância + estado no chão + altura).
Saídas: 2 ações exclusivas (Pular e Agachar).
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np


INPUT_LABELS = [
    "Ray Baixo",
    "Ray Cabeça",
    "Ray Diag. ↓",
    "Ray Diag. ↑",
    "Ray Curto",
    "No Chão",
    "Altura",
]

OUTPUT_LABELS = [
    "PULAR",
    "AGACHAR",
]

# 10 cores distintas (filtro de cor limpo para tema dark)
AGENT_PALETTE: List[Tuple[str, Tuple[int, int, int]]] = [
    ("Azul", (79, 172, 254)),
    ("Rosa", (244, 114, 182)),
    ("Vermelho", (248, 113, 113)),
    ("Ciano", (34, 211, 238)),
    ("Esmeralda", (52, 211, 153)),
    ("Âmbar", (251, 191, 36)),
    ("Violeta", (167, 139, 250)),
    ("Laranja", (251, 146, 60)),
    ("Lima", (163, 230, 53)),
    ("Coral", (251, 113, 133)),
]


class NeuralNetwork:
    """Rede neural real de 2 camadas (7 -> 8 -> 2) com ativação tanh / sigmoid."""

    def __init__(self, n_inputs: int = 7, n_hidden: int = 8, n_outputs: int = 2):
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_outputs = n_outputs

        # Inicialização Xavier/Glorot para gradientes/ativações equilibradas
        self.w1 = np.random.randn(n_inputs, n_hidden) * np.sqrt(2.0 / (n_inputs + n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.w2 = np.random.randn(n_hidden, n_outputs) * np.sqrt(2.0 / (n_hidden + n_outputs))
        self.b2 = np.zeros(n_outputs)

        # Estado da última inferência (para telemetria da janela do Cérebro da IA)
        self.last_inputs = np.zeros(n_inputs)
        self.last_hidden = np.zeros(n_hidden)
        self.last_outputs = np.zeros(n_outputs)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        x = np.asarray(inputs, dtype=np.float64)
        self.last_inputs = x.copy()
        h = np.tanh(x @ self.w1 + self.b1)
        self.last_hidden = h.copy()
        logits = h @ self.w2 + self.b2
        # Sigmoid para probabilidades de Pular e Agachar (0..1)
        out = 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))
        self.last_outputs = out.copy()
        return out

    def decide(self, inputs: np.ndarray) -> Tuple[bool, bool]:
        """Retorna (pular, agachar) a partir das saídas reais da rede neural."""
        out = self.forward(inputs)
        jump_val, crouch_val = float(out[0]), float(out[1])
        jump = jump_val > 0.55 and jump_val >= crouch_val
        crouch = crouch_val > 0.55 and crouch_val > jump_val
        return jump, crouch

    def clone(self) -> "NeuralNetwork":
        copy = NeuralNetwork(self.n_inputs, self.n_hidden, self.n_outputs)
        copy.w1 = self.w1.copy()
        copy.b1 = self.b1.copy()
        copy.w2 = self.w2.copy()
        copy.b2 = self.b2.copy()
        return copy

    def mutate(self, rate: float = 0.25, scale: float = 0.35) -> None:
        """Aplica mutação gaussiana real nos pesos e vieses."""
        for arr in (self.w1, self.b1, self.w2, self.b2):
            mask = np.random.rand(*arr.shape) < rate
            noise = np.random.randn(*arr.shape) * scale
            arr += mask * noise

    @staticmethod
    def crossover(parent_a: "NeuralNetwork", parent_b: "NeuralNetwork") -> "NeuralNetwork":
        """Cruzamento genético uniforme entre dois cérebros vencedores."""
        child = parent_a.clone()
        for attr in ("w1", "b1", "w2", "b2"):
            a = getattr(parent_a, attr)
            b = getattr(parent_b, attr)
            mask = np.random.rand(*a.shape) < 0.5
            setattr(child, attr, np.where(mask, a, b))
        return child

    def to_telemetry_dict(self) -> Dict:
        return {
            "inputs": [round(float(v), 3) for v in self.last_inputs],
            "hidden": [round(float(v), 3) for v in self.last_hidden],
            "outputs": [round(float(v), 3) for v in self.last_outputs],
            "w1": [[round(float(v), 3) for v in row] for row in self.w1],
            "w2": [[round(float(v), 3) for v in row] for row in self.w2],
            "input_labels": INPUT_LABELS,
            "output_labels": OUTPUT_LABELS,
        }

    def to_dict(self) -> Dict:
        return {
            "n_inputs": self.n_inputs,
            "n_hidden": self.n_hidden,
            "n_outputs": self.n_outputs,
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
            "w2": self.w2.tolist(),
            "b2": self.b2.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "NeuralNetwork":
        net = cls(data["n_inputs"], data["n_hidden"], data["n_outputs"])
        net.w1 = np.array(data["w1"], dtype=np.float64)
        net.b1 = np.array(data["b1"], dtype=np.float64)
        net.w2 = np.array(data["w2"], dtype=np.float64)
        net.b2 = np.array(data["b2"], dtype=np.float64)
        return net

    def save(self, directory: str, generation: int = 1) -> str:
        os.makedirs(directory, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ia_ger{generation}_{stamp}.json"
        path = os.path.join(directory, filename)
        payload = {
            "version": 1,
            "generation": generation,
            "saved_at": stamp,
            "network": self.to_dict(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> Tuple["NeuralNetwork", int]:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        net = cls.from_dict(payload["network"])
        return net, int(payload.get("generation", 1))


class PopulationManager:
    """Gerencia populações de 10 IAs com herança do melhor indivíduo e mutação."""

    def __init__(self, size: int = 10):
        self.size = size
        self.generation = 1
        self.brains: List[NeuralNetwork] = [NeuralNetwork() for _ in range(size)]
        self.best_fitness_ever: float = 0.0
        self.best_brain_ever: Optional[NeuralNetwork] = None

    def reset(self) -> None:
        self.generation = 1
        self.brains = [NeuralNetwork() for _ in range(self.size)]
        self.best_fitness_ever = 0.0
        self.best_brain_ever = None

    def evolve(self, fitness_scores: List[float]) -> None:
        """
        Cria a próxima geração herdando do agente que foi mais longe.
        O agente #0 (primeiro spawnado da nova geração) é o campeão elitista,
        facilitando a visualização clara da evolução na janela do Cérebro da IA.
        """
        ranked = sorted(
            zip(fitness_scores, self.brains),
            key=lambda pair: pair[0],
            reverse=True,
        )
        top_fit, top_brain = ranked[0]
        second_brain = ranked[1][1] if len(ranked) > 1 else top_brain
        third_brain = ranked[2][1] if len(ranked) > 2 else second_brain

        if top_fit >= self.best_fitness_ever or self.best_brain_ever is None:
            self.best_fitness_ever = top_fit
            self.best_brain_ever = top_brain.clone()

        champion = self.best_brain_ever
        next_gen: List[NeuralNetwork] = []

        # #0: Clone exato do melhor (Elitismo)
        next_gen.append(champion.clone())

        # #1..#2: Mutação leve do melhor (refinamento fino)
        for _ in range(2):
            child = champion.clone()
            child.mutate(rate=0.22, scale=0.25)
            next_gen.append(child)

        # #3..#6: Cruzamento dos 2 melhores + mutação moderada
        for _ in range(4):
            child = NeuralNetwork.crossover(champion, second_brain)
            child.mutate(rate=0.32, scale=0.40)
            next_gen.append(child)

        # #7..#9: Exploração mais forte a partir do top 3 para vencer novos obstáculos
        parents = [champion, second_brain, third_brain]
        for i in range(self.size - len(next_gen)):
            child = parents[i % len(parents)].clone()
            child.mutate(rate=0.50, scale=0.70)
            next_gen.append(child)

        self.brains = next_gen[: self.size]
        self.generation += 1


class SoloAdapter:
    """
    Modo Solo: reutiliza a IA vencedora sem gerar novas gerações de 10 agentes.
    Se o usuário alterar o terreno e a IA falhar em um novo obstáculo, ela tenta
    novamente sozinha aplicando pequenos ajustes locais (1+1 hill-climbing)
    e mantém apenas o que melhora sua distância.
    """

    def __init__(self, base_brain: NeuralNetwork):
        self.best_brain = base_brain.clone()
        self.current_brain = base_brain.clone()
        self.best_distance = 0.0
        self.attempts = 1

    def reset_map_progress(self) -> None:
        self.best_distance = 0.0
        self.attempts = 1
        self.current_brain = self.best_brain.clone()

    def on_fail(self, distance_reached: float) -> NeuralNetwork:
        """Registra resultado da tentativa solo e gera próximo ajuste leve."""
        if distance_reached > self.best_distance:
            self.best_distance = distance_reached
            self.best_brain = self.current_brain.clone()
        self.attempts += 1
        candidate = self.best_brain.clone()
        # Pequeno ajuste local para reaprender o novo obstáculo sozinha
        candidate.mutate(rate=0.20, scale=0.28)
        self.current_brain = candidate
        return self.current_brain
