"""Valida los ajustes por pista del profesor: para cada pista compara, en mangas con rivales, los parámetros con su
ajuste propio frente a los mismos sin él (parámetros generales). Revierte (borra el ajuste) si no mejora.

    python -m ppo_rl.analysis.pertrack_validate --params ppo_rl/teacher_params.json --tracks a b c [--apply]
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..teacher_eval import run_many


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="ppo_rl/teacher_params.json")
    ap.add_argument("--tracks", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[61, 62, 63, 64, 65, 66])
    ap.add_argument("--slots", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--apply", action="store_true", help="quitar del fichero los ajustes que no mejoran")
    args = ap.parse_args()
    base = json.loads(Path(args.params).read_text())
    over = dict(base.get("_tracks") or {})
    drop = []
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for t in args.tracks:
            if t not in over:
                print(f"[val] {t}: sin ajuste propio", flush=True)
                continue
            res = []
            for params in (base, {**base, "_tracks": {k: v for k, v in over.items() if k != t}}):
                specs = [dict(track=t, reverse=False, karts=8, laps=3, seed=s, slot=sl, params=params, ai=False,
                              max_seconds=600.0, kart="tux", difficulty=2, tracker=True, rivals=3)
                         for s in args.seeds for sl in args.slots]
                rows = run_many(pool, specs)
                res.append((float(np.mean([r["time"] + 2.0 * r["rescues"] for r in rows])),
                            float(np.mean([r["rank"] for r in rows])), float(np.mean([r["rank"] == 1 for r in rows]))))
            better = res[0][0] <= res[1][0] + 0.3
            if not better:
                drop.append(t)
            print(f"[val] {t:22s} con ajuste {res[0][0]:6.1f} s p{res[0][1]:.2f} {100 * res[0][2]:3.0f}% | "
                  f"general {res[1][0]:6.1f} s p{res[1][1]:.2f} {100 * res[1][2]:3.0f}% -> {'OK' if better else 'REVERTIR'}",
                  flush=True)
    if args.apply and drop:
        cur = json.loads(Path(args.params).read_text())
        for t in drop:
            cur.get("_tracks", {}).pop(t, None)
        Path(args.params).write_text(json.dumps(cur, indent=1))
        print(f"[val] ajustes quitados: {drop}")


if __name__ == "__main__":
    main()
