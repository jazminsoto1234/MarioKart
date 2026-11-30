"""Simulador SIN render (GraphicsConfig.none) para afinar y evaluar el profesor con estado.

Mismo motor, misma física y mismos bots que el entorno de PPO, pero sin dibujar: miles de
ticks por segundo. Solo sirve para controladores que usan el estado privilegiado.
Un proceso = un `pystk2.init`; usar con multiprocessing (spawn).
"""
from __future__ import annotations

import numpy as np

_P = None


def _pystk():
    global _P
    if _P is None:
        from stk_agent.runtime import register_dll_directory
        register_dll_directory()
        import pystk2
        g = pystk2.GraphicsConfig.none()
        pystk2.init(g)
        _P = pystk2
    return _P


class FastRace:
    """Una carrera sin render. El kart `slot` lo controla el llamador; el resto, la IA del juego."""

    def __init__(self, track: str, *, num_karts=1, laps=1, difficulty=2, reverse=False, seed=0,
                 slot=0, kart="tux", tick_hz=60, ai_player=False, extra_slots=()):
        from stk_agent.backend import extract_world
        self._extract = extract_world
        p = _pystk()
        self.p, self.slot, self.tick_hz = p, slot, tick_hz
        self.extra_slots = tuple(sorted(s for s in extra_slots if s != slot and s < num_karts))   # rivales (tux)
        self.player_slots = tuple(sorted((slot, *self.extra_slots)))
        cfg = p.RaceConfig()
        cfg.track, cfg.laps, cfg.seed, cfg.reverse = track, laps, seed, reverse
        cfg.difficulty, cfg.num_kart, cfg.step_size = difficulty, num_karts, 1.0 / tick_hz
        cfg.num_cameras = 0
        while len(cfg.players) < num_karts:
            cfg.players.append(p.PlayerConfig())
        rng = np.random.default_rng(seed)
        pool = sorted(p.list_karts())
        if kart == "random":
            kart = str(rng.choice(pool))
        self.kart = kart
        for s in range(num_karts):
            pc = cfg.players[s]
            mine = s == slot
            rival = s in self.extra_slots
            pc.kart = kart if (mine or rival) else str(rng.choice(pool))   # bots con kart aleatorio, como el harness
            pc.controller = (p.PlayerConfig.Controller.PLAYER_CONTROL if (mine and not ai_player) or rival
                             else p.PlayerConfig.Controller.AI_CONTROL)
            pc.camera_mode = p.PlayerConfig.CameraMode.OFF
        self.ai_player = ai_player
        self.race = p.Race(cfg)
        self.race.start()
        self.world = p.WorldState()
        n_players = len(self.player_slots) - (1 if ai_player else 0)
        self.running = bool(self.race.step([p.Action() for _ in range(n_players)]) if n_players else self.race.step())
        self.player_ix = 0   # get_kart_action indexa jugadores humanos; con IA en el slot se lee por kart
        t = p.Track()
        t.update()
        successors = list(t.successors)
        self.track = {"length": np.asarray(t.length, np.float32),
                      "path_nodes": np.asarray(t.path_nodes, np.float32).copy(),
                      "path_width": np.asarray(t.path_width, np.float32).reshape(-1).copy(),
                      "path_distance": np.asarray(t.path_distance, np.float32).copy(),
                      "successor_offsets": np.concatenate(([0], np.cumsum([len(x) for x in successors]))).astype(np.int64),
                      "successor_values": np.asarray([v for x in successors for v in x], np.int32)}
        self.ticks = 0

    def state(self) -> dict:
        self.world.update()
        return self._extract(self.world)

    def _native(self, action: dict | None):
        if action is None:
            return self.p.Action()
        native = self.p.Action(**{k: v for k, v in action.items() if k != "look_back"})
        if action.get("look_back", False):
            native.look_back = True
        return native

    def step(self, action: dict | None = None, extra: dict | None = None):
        """action: nuestro kart. extra: {slot: acción} de los rivales controlados."""
        acts = []
        for s in self.player_slots:
            if s == self.slot:
                if not self.ai_player:
                    acts.append(self._native(action))
            else:
                acts.append(self._native((extra or {}).get(s)))
        self.running = bool(self.race.step(acts) if acts else self.race.step())
        self.ticks += 1

    def player_action(self) -> dict:
        a = self.race.get_kart_action(0)
        return {k: getattr(a, k) for k in ("steer", "acceleration", "brake", "nitro", "drift", "fire", "rescue")}

    def close(self):
        import gc
        self.world = None
        self.race.stop()
        self.race = None
        gc.collect()
