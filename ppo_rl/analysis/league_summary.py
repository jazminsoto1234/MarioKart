"""Resume una liga del toolkit (stk_agent league ... --execute): puestos y tiempos por agente.

    python -m ppo_rl.analysis.league_summary runs/league/<carpeta>
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    root = Path(sys.argv[1])
    races = []
    for f in sorted(root.glob("race_*/result.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("results"):
            races.append(d)
    by = defaultdict(list)
    for d in races:
        res = d["results"]
        order = sorted(res, key=lambda r: r["native_position"])
        for r in res:
            among = 1 + sum(o["native_position"] < r["native_position"] for o in res)
            by[r["name"]].append((r["native_position"], among, r["finish_time"], r["slot"], d["settings"]["track"], r["finished"]))
        print(f"{d['settings']['track']:12s} s{d['settings']['seed']} " + "  ".join(
            f"{r['name']}@{r['slot']}: p{r['native_position']} {('%.1f s' % r['finish_time']) if r['finish_time'] else 'NO'}" for r in order)
            + f"  [{d.get('status')}]")
    print(f"\n{len(races)} carreras válidas")
    print(f"{'agente':22s} {'puesto (8 karts)':>16s} {'entre agentes':>14s} {'gana':>6s} {'tiempo':>8s} {'termina':>8s}")
    for name, rows in sorted(by.items(), key=lambda kv: np.mean([r[0] for r in kv[1]])):
        t = [r[2] for r in rows if r[2]]
        print(f"{name:22s} {np.mean([r[0] for r in rows]):16.2f} {np.mean([r[1] for r in rows]):14.2f} "
              f"{100 * np.mean([r[0] == 1 for r in rows]):5.0f}% {(np.mean(t) if t else float('nan')):8.1f} "
              f"{100 * np.mean([r[5] for r in rows]):7.0f}%")


if __name__ == "__main__":
    main()
