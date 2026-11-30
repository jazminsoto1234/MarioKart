"""Evalúa agentes de píxeles en MANGAS como `stk_agent league`, pero en un solo proceso (cabe en RAM junto
al entrenamiento) y reanudable.

    python -m ppo_rl.analysis.heat_eval ppo_rl/agent_X.json ppo_rl/agent_op_bc.json ppo_rl/agent_op_ppo1.json \
        ppo_rl/agent_op_dagger1.json --seeds 1 2 3 --out runs/heats/X

Como la liga: agente i en el slot (i + rotación) % n, todas las rotaciones por seed, configs/evaluation.json
(8 karts, Expert, 3 vueltas, tux), los demás karts son bots. Guarda cada manga en <out>/heats.json y al
final imprime, por agente, puesto medio entre los 8, puesto entre agentes, victorias y tiempo.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from stk_agent.config import Participant, RaceSettings
from stk_agent.engine import Engine

NEUTRAL = {"steer": 0.0, "acceleration": 0.0, "brake": False, "nitro": False, "drift": False, "fire": False,
           "rescue": False}


def load(manifest, idx):
    man = json.loads(Path(manifest).read_text())
    base = Path(manifest).resolve().parent
    spec = importlib.util.spec_from_file_location(f"agent_mod_{idx}", base / man["entry"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = dict(man["config"])
    cfg["checkpoint"] = str((base / cfg["checkpoint"]).resolve())
    return man.get("name", f"agent{idx}"), getattr(mod, man["class"])(cfg)


def run_heat(engine, s, agents, slots):
    names = [f"a{i}" for i in range(len(agents))]
    snap = engine.reset([Participant(nm, sl) for nm, sl in zip(names, slots)], s)["snapshot"]
    for _, ag in agents:
        ag.reset()
    actions = {nm: dict(NEUTRAL) for nm in names}
    done = {}
    while True:
        karts = {r["id"]: r for r in snap["state"]["karts"]}
        for nm, sl in zip(names, slots):
            if nm not in done and karts[sl]["has_finished_race"]:
                done[nm] = dict(pos=int(karts[sl]["position"]), time=float(karts[sl]["finish_time"]), finished=True)
        if len(done) == len(names) or snap["sim_time"] >= s.max_seconds or not snap["running"]:
            break
        if snap["frame_id"] % s.action_repeat == 0:
            for nm, sl, (_, ag) in zip(names, slots, agents):
                if nm in done:
                    actions[nm] = dict(NEUTRAL)
                else:
                    a = ag.act(snap["rgb"][nm])
                    actions[nm] = dict(a if isinstance(a, dict) else a.as_dict())
        snap = engine.step(actions, render=True)
    karts = {r["id"]: r for r in snap["state"]["karts"]}
    out = {}
    for nm, sl, (name, _) in zip(names, slots, agents):
        out[name] = done.get(nm) or dict(pos=int(karts[sl]["position"]), time=None, finished=False)
        out[name]["slot"] = sl
    return out


def summary(heats):
    by = {}
    for h in heats:
        res = h["results"]
        for name, r in res.items():
            among = 1 + sum(o["pos"] < r["pos"] for o in res.values())
            by.setdefault(name, []).append((r["pos"], among, r["time"], r["finished"]))
    print(f"\n{len(heats)} mangas")
    print(f"{'agente':22s} {'puesto (8 karts)':>16s} {'entre agentes':>14s} {'gana':>6s} {'tiempo':>8s} {'termina':>8s}")
    for name, rows in sorted(by.items(), key=lambda kv: np.mean([r[0] for r in kv[1]])):
        t = [r[2] for r in rows if r[2]]
        print(f"{name:22s} {np.mean([r[0] for r in rows]):16.2f} {np.mean([r[1] for r in rows]):14.2f} "
              f"{100 * np.mean([r[0] == 1 for r in rows]):5.0f}% {(np.mean(t) if t else float('nan')):8.1f} "
              f"{100 * np.mean([r[3] for r in rows]):7.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--track", default="lighthouse")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--rotations", type=int, nargs="*", default=None, help="por defecto, todas")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    file = out / "heats.json"
    heats = json.loads(file.read_text()) if file.exists() else []
    have = {(h["track"], h["seed"], h["rot"]) for h in heats}
    agents = [load(m, i) for i, m in enumerate(args.manifests)]
    n = len(agents)
    base = RaceSettings.load("configs/evaluation.json")
    with Engine(base.updated(track=args.track, seed=args.seeds[0])) as engine:
        for seed in args.seeds:
            for rot in (args.rotations if args.rotations is not None else range(n)):
                if (args.track, seed, rot) in have:
                    continue
                s = base.updated(track=args.track, seed=seed)
                res = run_heat(engine, s, agents, [(i + rot) % n for i in range(n)])
                heats.append(dict(track=args.track, seed=seed, rot=rot, results=res))
                file.write_text(json.dumps(heats, indent=1))
                print(f"[heat] {args.track} s{seed} rot{rot}: " + "  ".join(
                    f"{nm}@{r['slot']} p{r['pos']} {('%.1f' % r['time']) if r['time'] else 'NO'}"
                    for nm, r in sorted(res.items(), key=lambda kv: kv[1]["pos"])), flush=True)
    for _, ag in agents:
        if hasattr(ag, "close"):
            ag.close()
    summary([h for h in heats if h["track"] == args.track])


if __name__ == "__main__":
    main()
