"""Elige por pista entre variantes del profesor (p. ej. recoger ítems o no) con carreras de 8 karts.

    python -m ppo_rl.analysis.pertrack_select --params ppo_rl/teacher_params_v3.json \
        --variant collect_reach=0 --variant avoid_margin=0 --out ppo_rl/teacher_params_v3.json

Para cada pista corre la base y cada variante (mismas seeds y salidas) y se queda con la de menor
tiempo medio (+2 s por rescate). Escribe los ajustes ganadores en params["_tracks"][pista].
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..config import load_config
from ..teacher_eval import run_many


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--variant", action="append", default=[], help="k=v[,k=v] (se puede repetir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tracks", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6, 7, 8])
    ap.add_argument("--slots", type=int, nargs="*", default=[0, 3, 7])
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-gain", type=float, default=0.7, help="s de mejora mínima para preferir una variante")
    args = ap.parse_args()
    base = json.loads(Path(args.params).read_text())
    tracks = args.tracks or load_config("ppo_rl/configs/main.yaml").env.train_tracks
    variants = [{}] + [{k: float(v) for k, v in (x.split("=") for x in var.split(","))} for var in args.variant]
    overrides = dict(base.get("_tracks") or {})
    log = {}
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for t in tracks:
            cur = dict(overrides.get(t, {}))
            res = []
            for var in variants:
                p = {**base, "_tracks": {**overrides, t: {**cur, **var}}}
                specs = [dict(track=t, reverse=False, karts=8, laps=args.laps, seed=s, slot=sl, params=p, ai=False,
                              max_seconds=500.0, kart="tux", difficulty=2, tracker=True)
                         for s in args.seeds for sl in args.slots]
                rows = run_many(pool, specs)
                cost = float(np.mean([r["time"] + 2.0 * r["rescues"] for r in rows]))
                res.append((cost, float(np.mean([r["rank"] for r in rows])), float(np.mean([r["rescues"] for r in rows]))))
            best = int(np.argmin([c for c, _, _ in res]))
            if best != 0 and res[0][0] - res[best][0] < args.min_gain:
                best = 0
            if best != 0:
                overrides[t] = {**cur, **variants[best]}
            log[t] = dict(results=res, chosen=variants[best])
            print(f"[sel] {t:22s} " + " | ".join(f"{c:6.1f}s p{r:.2f} r{x:.1f}" for c, r, x in res)
                  + f" -> {variants[best] or 'base'}", flush=True)
            Path(args.out).write_text(json.dumps({**base, "_tracks": overrides}, indent=1))
    Path(args.out).with_suffix(".select.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
