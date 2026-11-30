"""Rivales simulados para entrenar y medir en condiciones de MANGA (stk_agent league).

En la liga, otros 3 agentes de píxeles salen en los puestos 0-3 junto al nuestro, con el mismo kart
(tux). Suelen ser más lentos que los bots Expert y disparan cada ítem en cuanto lo recogen. Aquí se
imitan con conductores programados (ppo_rl/teacher.py) con distinto nivel, ruido en el volante y
"dispara ya". Se controlan con el estado del juego: no necesitan cámara, así que no cuestan render.

    Rival(track, nombre_pista, slot, rng)      .act(state) → acción del motor (dict)

Perfiles (medidos aparte con teacher_eval --profile): novato ≈ agente de BC, medio ≈ DAgger v1,
fuerte ≈ un agente tan rápido como los bots.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

from .features import find_kart, policy_to_env
from .teacher import Teacher

HERE = Path(__file__).resolve().parent
NEUTRAL = {"steer": 0.0, "acceleration": 0.0, "brake": False, "nitro": False, "drift": False, "fire": False,
           "rescue": False}
_OFF = dict(collect_reach=0.0, avoid_margin=0.0, defend_mode=0.0)
PROFILES = {
    # nombre: (fichero de parámetros, sobrescrituras, factor de velocidad en curva, ruido de volante, probabilidad)
    "novato": ("teacher_params_v1_20261116.json", dict(skid_mode=0.0, items_mode=0.0, **_OFF), 0.55, 0.25, 0.40),
    "medio": ("teacher_params_v1_20261116.json", dict(skid_mode=0.0, items_mode=0.0, **_OFF), 0.85, 0.12, 0.35),
    "fuerte": ("teacher_params_v2.json", dict(items_mode=0.0, **_OFF), 1.0, 0.05, 0.25),
}
_CACHE: dict = {}


def profile_params(name: str) -> tuple[dict, float]:
    if name not in _CACHE:
        file, over, lat, noise, _ = PROFILES[name]
        p = {k: v for k, v in json.loads((HERE / file).read_text()).items() if not k.startswith("_")}
        p.update(over)
        p["lat_acc"] = float(p.get("lat_acc", 30.0)) * lat
        _CACHE[name] = (p, noise)
    return _CACHE[name]


def sample_profile(rng) -> str:
    names = list(PROFILES)
    w = np.array([PROFILES[n][4] for n in names])
    return str(rng.choice(names, p=w / w.sum()))


class Rival:
    def __init__(self, track: dict, track_name: str, slot: int, rng, profile: str | None = None):
        self.profile = profile or sample_profile(rng)
        params, self.sigma = profile_params(self.profile)
        self.teacher = Teacher(track, dict(params), None)      # sin ajustes por pista: no es "nuestro" profesor
        self.slot, self.rng = slot, rng
        self.noise = 0.0
        self.hist: deque = deque()
        self.last_rescue = -1e9

    def act(self, state: dict) -> dict:
        k = find_kart(state, self.slot)
        if k["has_finished_race"]:
            return dict(NEUTRAL)
        a = self.teacher.act(state, self.slot)
        self.noise = 0.9 * self.noise + 0.436 * float(self.rng.normal(0.0, self.sigma))    # AR(1), var. estacionaria σ²
        a[0] = float(np.clip(a[0] + self.noise, -1, 1))
        t = float(state["time"])
        self.hist.append((t, float(k["overall_distance"])))
        while self.hist and t - self.hist[0][0] > 3.0:
            self.hist.popleft()
        rescue = False
        if (t - self.last_rescue > 6.0 and t - self.hist[0][0] > 2.7
                and self.hist[-1][1] - self.hist[0][1] < 1.5):
            rescue, self.last_rescue = True, t
            self.hist.clear()
        return policy_to_env(a, rescue=rescue)
