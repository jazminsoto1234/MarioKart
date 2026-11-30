"""Evaluación con el harness OFICIAL (stk_agent.evaluation.run_race): la cifra que cuenta.

    python -m ppo_rl.official_eval ppo_rl/agent.json --tracks lighthouse zengarden --seeds 1 2 \
        --slots 0 3 --out runs/official_eval/main

Usa configs/evaluation.json (8 karts, dificultad 2, 3 vueltas) cambiando pista, semilla y slot.
Cada carrera se guarda en <out>/<pista>_s<seed>_slot<k>/result.json; al final imprime un resumen
(posición media, % victorias, % podio, % terminadas). Reanudable: salta carreras ya hechas.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stk_agent.config import RaceSettings
from stk_agent.evaluation import run_race


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--config", default="configs/evaluation.json")
    ap.add_argument("--tracks", nargs="+", default=["lighthouse"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--slots", type=int, nargs="+", default=[0])
    ap.add_argument("--laps", type=int)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from .session import keep_awake
    keep_awake(True)  # que Windows no suspenda a mitad de una carrera de madrugada
    base = RaceSettings.load(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for track in args.tracks:
        for seed in args.seeds:
            for slot in args.slots:
                name = f"{track}{'_rev' if args.reverse else ''}_s{seed}_slot{slot}"
                race_dir = out / name
                res_file = race_dir / "result.json"
                if res_file.exists() and json.loads(res_file.read_text(encoding="utf-8")).get("status") in ("finished", "time_limit"):
                    rep = json.loads(res_file.read_text(encoding="utf-8"))
                else:
                    if race_dir.exists():
                        import shutil
                        shutil.rmtree(race_dir)
                    s = base.updated(track=track, seed=seed, reverse=args.reverse,
                                     **({"laps": args.laps} if args.laps else {}))
                    rep = run_race([args.manifest], s, race_dir, slots=[slot])
                r = rep["results"][0]
                rows.append({"race": name, "pos": r["native_position"], "finished": r["finished"],
                             "time": r["finish_time"]})
                print(f"[eval] {name}: puesto {r['native_position']} "
                      f"{'terminó en %.1f s' % r['finish_time'] if r['finished'] else 'NO terminó'}", flush=True)
    pos = np.array([r["pos"] for r in rows])
    summary = {"races": len(rows), "mean_pos": float(pos.mean()), "win": float((pos == 1).mean()),
               "podium": float((pos <= 3).mean()), "finished": float(np.mean([r["finished"] for r in rows])),
               "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[eval] {len(rows)} carreras | puesto medio {summary['mean_pos']:.2f} | victorias "
          f"{summary['win']:.0%} | podio {summary['podium']:.0%} | terminadas {summary['finished']:.0%}")


if __name__ == "__main__":
    main()
