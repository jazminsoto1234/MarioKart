"""Qué le hace perder tiempo al profesor en carrera: explosiones, aplastamientos, accesorios, fuera de pista.

    python -m ppo_rl.analysis.hit_stats --track lighthouse --seeds 1 2 3 4 --slots 0 3 7
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..features import SkidTracker, drop_look_back, find_kart, policy_to_env
from ..teacher import Teacher
from ..vec_env import DRIVING_PHASES, start_action

ATT = {0: "paracaídas", 1: "yunque", 2: "bomba", 3: "matamoscas(nuestro)", 6: "escudo"}


def run(spec):
    from ..fastsim import FastRace
    race = FastRace(spec["track"], num_karts=spec["karts"], laps=3, seed=spec["seed"], slot=spec["slot"], kart="tux")
    slot = spec["slot"]
    teacher = Teacher(race.track, spec["params"], spec["track"])
    tracker = SkidTracker()
    tick, state = 0, race.state()
    while state["phase"] not in DRIVING_PHASES and tick < 900:
        race.step(start_action(tick, 246))
        tick += 1
        state = race.state()
    t0 = tick
    k = find_kart(state, slot)
    secs = Counter()
    events = Counter()
    prev_v, stopped, squash, prev_att = 0.0, 0, 0, 9
    rank_sum, n = 0.0, 0
    while race.running and not k["has_finished_race"] and tick - t0 < 400 * 60:
        loc0 = np.asarray(k["location"], np.float64)[[0, 2]]
        near = {1: 99.0, 4: 99.0}          # plátano y chicle más cercanos ANTES de avanzar
        for it in state.get("items", []):
            typ = int(it.get("type") or 0)
            if typ in near:
                near[typ] = min(near[typ], float(np.hypot(*(np.asarray(it["location"], np.float64)[[0, 2]] - loc0))))
        a = teacher.act(state, slot).copy()
        a[0] = teacher.ctx["steer_frac"]
        env_a = policy_to_env(a, tracker=tracker)
        for r in range(4):
            race.step(drop_look_back(env_a) if r >= 2 else env_a)
            tick += 1
        state = race.state()
        k = find_kart(state, slot)
        v = float(k["speed"])
        att = int(k["attachment"]["type"])
        dt = 4 / 60.0
        n += 1
        rank_sum += int(k["position"])
        if att in (0, 1, 2):
            secs[ATT[att]] += dt
            if prev_att != att:
                events[ATT[att]] += 1
                events["  de ellos por PLÁTANO pisado" if near[1] < 3.5 else "  de ellos por ítem de un rival"] += 1
        if float(k.get("shield_time") or 0) > 0:
            secs["escudo activo"] += dt
        if not k["is_on_road"]:
            secs["fuera de pista"] += dt
        if abs(v - 11.5) < 0.3:
            squash += 1
            secs["aplastado (11,5 m/s)"] += dt
            if squash == 8:
                events["aplastado"] += 1
        else:
            squash = 0
        if v < 2.0 and (tick - t0) > 180:
            stopped += 1
            secs["parado (<2 m/s)"] += dt
            if stopped == 1 and prev_v > 8.0:
                events["frenazo en seco (explosión/choque)"] += 1
        else:
            stopped = 0
        if v < 15.0:
            secs["lento (<15 m/s)"] += dt
        if near[4] < 2.5 and prev_v - v > 3.0:
            events["CHICLE pisado"] += 1
        prev_v, prev_att = v, att
    out = dict(time=float(k["finish_time"]) if k["has_finished_race"] else (tick - t0) / 60.0, rank=int(k["position"]),
               mean_rank=rank_sum / max(n, 1), secs=dict(secs), events=dict(events), slot=slot, seed=spec["seed"])
    race.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="lighthouse")
    ap.add_argument("--params", default="ppo_rl/teacher_params.json")
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--slots", type=int, nargs="*", default=[0, 3, 7])
    ap.add_argument("--karts", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    params = json.loads(Path(args.params).read_text())
    specs = [dict(track=args.track, seed=s, slot=min(sl, args.karts - 1), karts=args.karts, params=params)
             for s in args.seeds for sl in args.slots]
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = [j.get(timeout=300) for j in [pool.apply_async(run, (s,)) for s in specs]]
    print(f"{len(rows)} carreras en {args.track}: tiempo medio {np.mean([r['time'] for r in rows]):.1f} s, puesto {np.mean([r['rank'] for r in rows]):.2f}")
    for sl in sorted({r["slot"] for r in rows}):
        g = [r for r in rows if r["slot"] == sl]
        print(f"  salida {sl}: {np.mean([r['time'] for r in g]):.1f} s, puesto final {np.mean([r['rank'] for r in g]):.2f}, puesto medio durante la carrera {np.mean([r['mean_rank'] for r in g]):.2f}")
    keys = sorted({k for r in rows for k in r["secs"]})
    print("segundos por carrera (media):")
    for key in keys:
        print(f"  {key:26s} {np.mean([r['secs'].get(key, 0.0) for r in rows]):6.2f}")
    keys = sorted({k for r in rows for k in r["events"]})
    print("eventos por carrera (media):")
    for key in keys:
        print(f"  {key:36s} {np.mean([r['events'].get(key, 0) for r in rows]):5.2f}")
    worst = sorted(rows, key=lambda r: -r["time"])[:3]
    print("peores:", [(r["seed"], r["slot"], round(r["time"], 1), r["rank"], r["events"]) for r in worst])


if __name__ == "__main__":
    main()
