"""Traza una carrera con la configuración oficial y el agente de píxeles: qué pasó y cuándo.

    python -m ppo_rl.analysis.trace_race ppo_rl/agent_dagger2_0540.json --seed 42 [--track lighthouse] [--slot 0]

Imprime cada `--every` s: puesto, velocidad, si está en pista, ítem, accesorio (paracaídas, bomba...),
y marca los eventos: rescate pedido por el agente, parado (< 5 m/s), fuera de pista.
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
PU = {0: "-", 1: "chicle", 2: "tarta", 3: "bolo", 4: "zipper", 5: "desatascador", 6: "switch", 7: "matamoscas",
      8: "pelota", 9: "paracaídas", 10: "yunque"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--track", default="lighthouse")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--save", default=None, help="JSON con la traza completa por decisión")
    args = ap.parse_args()
    man = json.loads(Path(args.manifest).read_text())
    base = Path(args.manifest).resolve().parent
    spec = importlib.util.spec_from_file_location("agent_mod", base / man["entry"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = dict(man["config"])
    cfg["checkpoint"] = str((base / cfg["checkpoint"]).resolve())
    agent = getattr(mod, man["class"])(cfg)
    s = RaceSettings.load("configs/evaluation.json").updated(track=args.track, seed=args.seed)
    rows = []
    with Engine(s) as engine:
        snap = engine.reset([Participant("agent", args.slot)])["snapshot"]
        action = {"steer": 0.0, "acceleration": 0.0, "brake": False, "nitro": False, "drift": False, "fire": False,
                  "rescue": False}
        next_print, events = 0.0, []
        while True:
            k = next(r for r in snap["state"]["karts"] if r["id"] == args.slot)
            if k["has_finished_race"] or snap["sim_time"] >= s.max_seconds or not snap["running"]:
                break
            if snap["frame_id"] % s.action_repeat == 0:
                a = agent.act(snap["rgb"]["agent"])
                action = a if isinstance(a, dict) else a.as_dict()
                if action.get("rescue"):
                    events.append("RESCATE")
                if action.get("fire"):
                    events.append("dispara" + ("-atrás" if action.get("look_back") else ""))
            t = snap["sim_time"]
            phase = snap["state"].get("phase")
            if t >= next_print:
                sp = float(k["speed"])
                row = dict(t=round(t, 1), phase=phase, rank=int(k["position"]), v=round(sp, 1), road=bool(k["is_on_road"]),
                           lap=int(k["finished_laps"]), dist=round(float(k["overall_distance"]), 0),
                           pu=PU.get(int(k["powerup"]["type"]), "?"), att=ATT.get(int(k["attachment"]["type"]), "?"),
                           steer=round(float(action["steer"]), 2), drift=bool(action["drift"]),
                           nitro=bool(action["nitro"]), energy=round(float(k["energy"]), 1), events=sorted(set(events)),
                           v_pred=round(float(getattr(agent, "debug", {}).get("v_pred", -1)), 1))
                rows.append(row)
                flag = ("  <-- PARADO" if sp < 5 and t > 6 else "") + ("  (fuera)" if not row["road"] else "")
                print(f"{row['t']:6.1f}s {str(phase)[:6]:6s} p{row['rank']} v{row['v']:5.1f} (red {row['v_pred']:5.1f}) vuelta {row['lap']} d{row['dist']:6.0f} "
                      f"ítem {row['pu']:12s} acc {row['att']:10s} giro {row['steer']:+.2f} {'D' if row['drift'] else ' '}"
                      f"{'N' if row['nitro'] else ' '} e{row['energy']:4.1f} {' '.join(row['events'])}{flag}", flush=True)
                events = []
                next_print += args.every
            snap = engine.step({"agent": action}, render=True)
        k = next(r for r in snap["state"]["karts"] if r["id"] == args.slot)
        print(f"FIN: puesto {k['position']} tiempo {float(k['finish_time']):.1f} s")
        for r in sorted(snap["state"]["karts"], key=lambda r: r["position"]):
            print(f"  p{r['position']} slot {r['id']} {r['name']} t {float(r['finish_time']):.1f} dist {float(r['overall_distance']):.0f}")
    if args.save:
        Path(args.save).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
