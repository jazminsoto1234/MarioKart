"""Compara tramo a tramo una vuelta en solitario del profesor con la de la IA del juego.

    python -m ppo_rl.analysis.lap_compare --track lighthouse --params ppo_rl/teacher_params.json [--bin 25]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..features import SkidTracker, drop_look_back, find_kart, policy_to_env
from ..teacher import Teacher
from ..vec_env import DRIVING_PHASES, start_action


def lap(track, params, ai, laps=2):
    from ..fastsim import FastRace
    race = FastRace(track, num_karts=1, laps=laps, seed=1, slot=0, kart="tux", ai_player=ai)
    teacher = None if ai else Teacher(race.track, params, track)
    tracker = SkidTracker()
    tick, state = 0, race.state()
    while state["phase"] not in DRIVING_PHASES and tick < 900:
        race.step(None if ai else start_action(tick, 246))
        tick += 1
        state = race.state()
    rows, t0 = [], tick
    k = find_kart(state, 0)
    while race.running and not k["has_finished_race"] and tick - t0 < 200 * 60:
        if not ai:
            a = teacher.act(state, 0)
            drift_lbl = bool(a[2] > 0.5)
            a = a.copy()
            a[0] = teacher.ctx["steer_frac"]
            env_a = policy_to_env(a, tracker=tracker)
        for r in range(4):
            if ai:
                race.step()
            else:
                race.step(drop_look_back(env_a) if r >= 2 else env_a)
            tick += 1
        state = race.state()
        k = find_kart(state, 0)
        rows.append(((tick - t0) / 60.0, int(k["finished_laps"]), float(k["distance_down_track"]), float(k["speed"]),
                     bool(k["is_on_road"]), float(k["energy"]), (race.player_action()["drift"] if ai else drift_lbl),
                     (race.player_action()["nitro"] if ai else bool(a[4] > 0.5))))
    L = float(race.track["length"])
    race.close()
    return np.array(rows, float), L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="lighthouse")
    ap.add_argument("--params", default="ppo_rl/teacher_params.json")
    ap.add_argument("--bin", type=float, default=25.0)
    ap.add_argument("--lap", type=int, default=1, help="vuelta a comparar (0 = la de salida)")
    args = ap.parse_args()
    params = json.loads(Path(args.params).read_text())
    out = {}
    for name, ai in (("IA", True), ("profesor", False)):
        rows, L = lap(args.track, params, ai)
        r = rows[rows[:, 1] == args.lap]
        out[name] = r
        print(f"{name:9s} vuelta {args.lap}: {r[-1, 0] - r[0, 0]:.2f} s, v media {r[:, 3].mean():.1f}, drift {100 * r[:, 6].mean():.0f} %, "
              f"nitro {100 * r[:, 7].mean():.0f} %, fuera {100 * (1 - r[:, 4].mean()):.1f} %")
    edges = np.arange(0, L + args.bin, args.bin)
    print(f"{'tramo (m)':>12s} {'IA v':>6s} {'prof v':>6s} {'Δt (s)':>7s}  IA drift/nitro · prof drift/nitro · prof fuera")
    tot = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        seg = {}
        for name, r in out.items():
            m = (r[:, 2] >= a) & (r[:, 2] < b)
            seg[name] = r[m]
        if len(seg["IA"]) == 0 or len(seg["profesor"]) == 0:
            continue
        dt = (len(seg["profesor"]) - len(seg["IA"])) / 15.0
        tot += dt
        mark = "  <<<" if dt > 0.25 else ("  >" if dt < -0.15 else "")
        print(f"{a:5.0f}-{b:5.0f} {seg['IA'][:, 3].mean():6.1f} {seg['profesor'][:, 3].mean():6.1f} {dt:+7.2f}  "
              f"{100 * seg['IA'][:, 6].mean():3.0f}/{100 * seg['IA'][:, 7].mean():3.0f} · "
              f"{100 * seg['profesor'][:, 6].mean():3.0f}/{100 * seg['profesor'][:, 7].mean():3.0f} · "
              f"{100 * (1 - seg['profesor'][:, 4].mean()):3.0f}{mark}")
    print(f"total Δt = {tot:+.2f} s (positivo = el profesor pierde)")


if __name__ == "__main__":
    main()
