"""Comprueba la detección de pista del agente (cabeza `track`) en la salida de todas las pistas.

    python -m ppo_rl.analysis.track_detect_test ../entrega_prueba_dos/agent.json [--slots 0 1 2 3] [--seeds 1 2]

Para cada pista y puesto de salida corre la cuenta atrás y las primeras decisiones, y anota qué pista
detecta el agente y con qué confianza. Lo grave sería detectar "lighthouse" (u otra con especialista)
donde no lo es.
"""
from __future__ import annotations

import argparse
import torch
from collections import deque
import importlib.util
import json
from pathlib import Path

from stk_agent.config import Participant, RaceSettings
from stk_agent.engine import Engine

from ..config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--slots", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="*", default=[1])
    ap.add_argument("--tracks", nargs="*", default=None)
    args = ap.parse_args()
    man = json.loads(Path(args.manifest).read_text())
    base = Path(args.manifest).resolve().parent
    spec = importlib.util.spec_from_file_location("agent_mod", base / man["entry"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = dict(man["config"])
    cfg["checkpoint"] = str((base / cfg["checkpoint"]).resolve())
    cfg.setdefault("specialists", {})
    agent = getattr(mod, man["class"])(cfg)
    if not agent.specialists:          # sin especialista no se ejecuta la detección: se fuerza uno ficticio
        agent.specialists = {"__ninguna__": (agent.main_model, False)}
    tracks = args.tracks or load_config("ppo_rl/configs/main.yaml").env.train_tracks
    s0 = RaceSettings.load("configs/evaluation.json")
    ok = bad = unsure = 0
    false_special = []
    with Engine(s0.updated(track=tracks[0])) as engine:
        for t in tracks:
            line = []
            for seed in args.seeds:
                for slot in args.slots:
                    s = s0.updated(track=t, seed=seed)
                    snap = engine.reset([Participant("agent", slot)], s)["snapshot"]
                    agent.reset()
                    action = None
                    while agent.track is None and snap["sim_time"] < 25.0:
                        if snap["frame_id"] % s.action_repeat == 0:
                            a = agent.act(snap["rgb"]["agent"])
                            action = dict(a if isinstance(a, dict) else a.as_dict())
                        snap = engine.step({"agent": action}, render=True)
                    tp = agent.track_probs
                    probs = torch.stack(list(tp)).mean(0) if isinstance(tp, deque) else tp / tp.sum()
                    i = int(probs.argmax())
                    name, p = agent.track_names[i], float(probs[i])
                    det = agent.track
                    if det == t:
                        ok += 1
                    elif det == "?":
                        unsure += 1
                    else:
                        bad += 1
                    if det != t and det in ("lighthouse",):
                        false_special.append((t, slot, seed, p))
                    line.append(f"{'OK' if det == t else ('??' if det == '?' else 'MAL:' + det)}({name[:6]} {p:.2f})")
            print(f"{t:22s} " + " ".join(line), flush=True)
    n = ok + bad + unsure
    print(f"\ncorrectas {ok}/{n}, dudosas {unsure}, equivocadas {bad}; falsos 'lighthouse': {false_special}")


if __name__ == "__main__":
    main()
