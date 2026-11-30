"""Traza una MANGA (varios agentes de píxeles + bots, como `stk_agent league`) segundo a segundo.

    python -m ppo_rl.analysis.trace_heat ppo_rl/agent_A.json ppo_rl/agent_B.json ... --seed 1 [--rot 0]

El primer manifiesto es el agente que se analiza (se imprime su línea de tiempo); todos corren en este
proceso. Slots como en la liga: agente i en el slot (i + rot) % n.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from stk_agent.config import Participant, RaceSettings
from stk_agent.engine import Engine

ATT = {0: "paracaídas", 1: "yunque", 2: "bomba", 3: "matamoscas", 6: "escudo", 9: "-"}


def load(manifest, idx):
    man = json.loads(Path(manifest).read_text())
    base = Path(manifest).resolve().parent
    spec = importlib.util.spec_from_file_location(f"agent_mod_{idx}", base / man["entry"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = dict(man["config"])
    cfg["checkpoint"] = str((base / cfg["checkpoint"]).resolve())
    return man.get("name", f"agent{idx}"), getattr(mod, man["class"])(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--track", default="lighthouse")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rot", type=int, default=0)
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    agents = [load(m, i) for i, m in enumerate(args.manifests)]
    n = len(agents)
    slots = [(i + args.rot) % n for i in range(n)]
    names = [f"a{i}" for i in range(n)]
    s = RaceSettings.load("configs/evaluation.json").updated(track=args.track, seed=args.seed)
    rows = []
    with Engine(s) as engine:
        snap = engine.reset([Participant(nm, sl) for nm, sl in zip(names, slots)])["snapshot"]
        neutral = {"steer": 0.0, "acceleration": 0.0, "brake": False, "nitro": False, "drift": False, "fire": False,
                   "rescue": False}
        actions = {nm: dict(neutral) for nm in names}
        me = slots[0]
        next_print, events, hits = 0.0, [], 0
        prev_v = 0.0
        while True:
            karts = {r["id"]: r for r in snap["state"]["karts"]}
            k = karts[me]
            if k["has_finished_race"] or snap["sim_time"] >= s.max_seconds or not snap["running"]:
                break
            if snap["frame_id"] % s.action_repeat == 0:
                for nm, sl, (_, ag) in zip(names, slots, agents):
                    if karts[sl]["has_finished_race"]:
                        actions[nm] = dict(neutral)
                        continue
                    a = ag.act(snap["rgb"][nm])
                    actions[nm] = dict(a if isinstance(a, dict) else a.as_dict())
                if actions[names[0]].get("rescue"):
                    events.append("RESCATE")
            t = snap["sim_time"]
            loc = np.asarray(k["location"])[[0, 2]]
            near = sorted((float(np.hypot(*(np.asarray(r["location"])[[0, 2]] - loc))), r["id"]) for r in karts.values() if r["id"] != me)
            v = float(k["speed"])
            if prev_v - v > 6.0 and t > 6:
                who = "agente" if near[0][1] in slots else "bot"
                vy = float(np.asarray(k["velocity"])[1])
                events.append(f"FRENAZO({prev_v:.0f}->{v:.0f}; kart más cercano: {who} slot {near[0][1]} a {near[0][0]:.1f} m; "
                              f"en pista m {float(k['distance_down_track']):.0f}; vy {vy:+.1f}; "
                              f"{'en pista' if k['is_on_road'] else 'FUERA'}; giro {float(actions[names[0]]['steer']):+.2f})")
                hits += 1
            prev_v = v
            if t >= next_print:
                row = dict(t=round(t, 1), rank=int(k["position"]), v=round(v, 1), road=bool(k["is_on_road"]),
                           lap=int(k["finished_laps"]), att=ATT.get(int(k["attachment"]["type"]), "?"),
                           near=round(near[0][0], 1), near_is_agent=near[0][1] in slots,
                           steer=round(float(actions[names[0]]["steer"]), 2), acc=round(float(actions[names[0]]["acceleration"]), 2),
                           brake=bool(actions[names[0]]["brake"]), events=list(events))
                rows.append(row)
                flag = ("  <-- PARADO" if v < 5 and t > 6 else "") + ("  (fuera)" if not row["road"] else "")
                print(f"{row['t']:6.1f}s p{row['rank']} v{row['v']:5.1f} vuelta {row['lap']} acc {row['att']:10s} "
                      f"cerca {row['near']:5.1f} m ({'AGENTE' if row['near_is_agent'] else 'bot'}) giro {row['steer']:+.2f} "
                      f"gas {row['acc']:.1f}{' FRENO' if row['brake'] else ''} {' | '.join(events)}{flag}", flush=True)
                events = []
                next_print += args.every
            snap = engine.step(actions, render=True)
        print(f"FIN ({agents[0][0]} en slot {me}): frenazos {hits}")
        for r in sorted(snap["state"]["karts"], key=lambda r: r["position"]):
            who = agents[slots.index(r["id"])][0] if r["id"] in slots else "bot"
            print(f"  p{r['position']} slot {r['id']} {who:18s} t {float(r['finish_time']):.1f} dist {float(r['overall_distance']):.0f}")
    if args.save:
        Path(args.save).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
