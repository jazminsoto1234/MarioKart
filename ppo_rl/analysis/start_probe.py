"""Mide la cuenta atrás y el efecto de acelerar en distintos momentos de la salida.

    python -m ppo_rl.analysis.start_probe --track lighthouse

Para cada estrategia, acelera a fondo desde el tick indicado (en ticks de 60 Hz desde el
reset, que es lo mismo que ve el agente: `act` se llama cada 2 ticks desde el frame 0)
y mide la distancia recorrida 4 s después del GO.
"""
from __future__ import annotations

import argparse
import json

from stk_agent.config import Participant, RaceSettings
from stk_agent.engine import Engine


def run(engine, settings, start_tick: int, horizon_after_go: float = 4.0, slot: int = 0):
    snap = engine.reset([Participant("agent", slot)], settings)["snapshot"]
    timeline, go_time, tick = {}, None, 0
    while True:
        phase = snap["state"].get("phase")
        timeline.setdefault(phase, tick)
        if go_time is None and phase in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"):
            go_time = snap["sim_time"]
        if go_time is not None and snap["sim_time"] >= go_time + horizon_after_go:
            break
        acc = 1.0 if tick >= start_tick else 0.0
        snap = engine.step({"agent": {"steer": 0.0, "acceleration": acc, "brake": False, "nitro": False,
                                      "drift": False, "fire": False, "rescue": False}}, render=False)
        tick += 1
    k = next(x for x in snap["state"]["karts"] if x["id"] == slot)
    return {"start_tick": start_tick, "distance": round(float(k["overall_distance"]), 2),
            "speed": round(float(k.get("speed") or 0), 2), "timeline": timeline}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="lighthouse")
    ap.add_argument("--out", default="ppo_rl/analysis/out/start_probe.json")
    ap.add_argument("--scan", action="store_true", help="barrido tick a tick (pares) de SET a GO+10")
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--karts", type=int, default=8)
    ap.add_argument("--compare", type=int, nargs="*", help="ticks de arranque a comparar (6 semillas × 4 slots)")
    args = ap.parse_args()
    settings = RaceSettings(track=args.track, kart="tux", laps=1, num_karts=args.karts, difficulty=2, seed=args.seed,
                            player_slot=args.slot, max_seconds=60.0)
    if args.compare:
        # Robustez: misma pista, varias semillas y slots, comparando ticks de arranque
        rows = []
        with Engine(settings) as engine:
            for seed in range(1, 7):
                for slot in (0, 2, 3, 5):
                    s = settings.updated(seed=seed, player_slot=slot)
                    for t in args.compare:
                        rows.append((seed, slot, t, run(engine, s, t, slot=slot)["distance"]))
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh)
        for t in args.compare:
            d = [r[3] for r in rows if r[2] == t]
            print(f"{args.track} tick {t}: media {sum(d) / len(d):.2f} m (n={len(d)})", flush=True)
        return
    if args.scan:
        rows = []
        with Engine(settings) as engine:
            for t in range(240, 312, 2):
                r = run(engine, settings, t, slot=args.slot)
                rows.append((t - 301, r["distance"], r["speed"]))
        print(args.track, args.slot, " ".join(f"{d:+d}:{m}" for d, m, _ in rows), flush=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"track": args.track, "slot": args.slot, "rows": rows}, fh)
        return
    results = []
    with Engine(settings) as engine:
        base = run(engine, settings, 10**9 // 2)  # nunca acelera: solo para medir la línea de tiempo
        tl = base["timeline"]
        print("timeline (tick de inicio de cada fase):", tl)
        ready, set_, go = tl.get("READY_PHASE", 0), tl.get("SET_PHASE", 0), tl.get("GO_PHASE", 0)
        candidates = sorted({0, ready, ready + 30, set_, set_ + 15, set_ + 30, set_ + 40, set_ + 45,
                             set_ + 50, set_ + 55, go - 2, go, go + 6, go + 15, go + 30})
        for t in candidates:
            r = run(engine, settings, t)
            r["label"] = f"{t - go:+d} ticks vs GO"
            print(r["label"], r["distance"], "m", r["speed"], "m/s")
            results.append(r)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"timeline": tl, "results": results}, fh, indent=1)


if __name__ == "__main__":
    main()
