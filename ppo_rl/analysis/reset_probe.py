"""Busca qué reinicios hacen caer al simulador nativo.

    python -m ppo_rl.analysis.reset_probe --karts 8 --base-karts 8

Reinicia un mismo Engine por todas las pistas (y en reversa), avanza unos ticks con render y
anota cada configuración ANTES del reset, para saber cuál lo tumba.
"""
from __future__ import annotations

import argparse
import itertools
import sys

from stk_agent.config import Participant, RaceSettings
from stk_agent.engine import Engine

TRACKS_ALL = ["abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
          "gran_paradiso_island", "hacienda", "lighthouse", "mines", "minigolf", "olivermath",
          "ravenbridge_mansion", "sandtrack", "scotland", "snowmountain", "snowtuxpeak",
          "stk_enterprise", "volcano_island", "xr591", "zengarden"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--karts", type=int, nargs="+", default=[8])
    ap.add_argument("--base-karts", type=int, default=8)
    ap.add_argument("--laps", type=int, nargs="+", default=[1])
    ap.add_argument("--reverse", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--ticks", type=int, default=40)
    ap.add_argument("--tracks", nargs="+", default=TRACKS_ALL)
    args = ap.parse_args()
    base = RaceSettings(track="lighthouse", kart="random", laps=1, num_karts=args.base_karts, difficulty=2,
                        seed=1, player_slot=0, max_seconds=60.0)
    n = 0
    with Engine(base) as engine:
        for track, rev, karts, laps in itertools.product(args.tracks, args.reverse, args.karts, args.laps):
            s = base.updated(track=track, reverse=bool(rev), num_karts=karts, laps=laps, seed=n + 1,
                             player_slot=n % karts)
            print(f"reset {n}: {track} rev={rev} karts={karts} laps={laps} slot={s.player_slot}", flush=True)
            engine.reset([Participant("agent", s.player_slot)], s)
            for t in range(args.ticks):
                engine.step({"agent": {"steer": 0.0, "acceleration": 1.0, "brake": False, "nitro": False,
                                       "drift": False, "fire": False, "rescue": False}}, render=t % 4 == 3)
            n += 1
    print(f"OK: {n} reinicios sin caídas", flush=True)


if __name__ == "__main__":
    sys.exit(main())
