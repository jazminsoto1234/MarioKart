"""Fuerza al kart contra el borde en varias ventanas y registra velocidad real, velocidad estimada por la
red y diferencia entre frames (1 s), para calibrar la regla de rescate del agente."""
import sys, os, json, importlib.util
sys.path.insert(0, os.getcwd())
from pathlib import Path
from collections import deque
import numpy as np
from stk_agent.config import Participant, RaceSettings
from stk_agent.engine import Engine

if __name__ == '__main__':
    man_path, track, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    man = json.loads(Path(man_path).read_text()); base = Path(man_path).resolve().parent
    spec = importlib.util.spec_from_file_location("agent_mod", base / man["entry"]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    cfg = dict(man["config"]); cfg["checkpoint"] = str((base / cfg["checkpoint"]).resolve())
    pass          # sin rescate propio: queremos ver el atasco
    agent = getattr(mod, man["class"])(cfg)
    s = RaceSettings.load("configs/evaluation.json").updated(track=track, seed=seed, max_seconds=130.0)
    windows = [(12, 22, 1.0), (40, 52, -1.0), (70, 82, 1.0), (100, 112, -1.0)]
    rows = []; hist = deque(maxlen=15); resc = []
    with Engine(s) as engine:
        snap = engine.reset([Participant("agent", 0)])["snapshot"]
        action = None
        while snap["running"] and snap["sim_time"] < s.max_seconds:
            k = next(r for r in snap["state"]["karts"] if r["id"] == 0)
            if k["has_finished_race"]: break
            t = snap["sim_time"]
            if snap["frame_id"] % s.action_repeat == 0:
                a = agent.act(snap["rgb"]["agent"]); action = dict(a if isinstance(a, dict) else a.as_dict())
                if action.get('rescue'): resc.append(round(t, 1))
                forced = next((st for a0, a1, st in windows if a0 <= t < a1), None)
                if forced is not None:
                    action.update(steer=forced, acceleration=1.0, brake=False, drift=False)
                if agent.stack is not None and agent.decisions > 0 and snap["frame_id"] % (2 * s.action_repeat) == 0:
                    g = agent.stack.buf[0, -3:].float().mean(0)
                    d = float((g - hist[0]).abs().mean()) if len(hist) == hist.maxlen else -1.0
                    hist.append(g)
                    rows.append(dict(t=round(t, 2), v=float(k["speed"]), v_pred=agent.debug.get("v_pred", -1), diff=d,
                                     forced=forced is not None, road=bool(k["is_on_road"]), lon=float(action["acceleration"])))
            snap = engine.step({"agent": action or {"steer":0.0,"acceleration":0.0,"brake":False,"nitro":False,"drift":False,"fire":False,"rescue":False}}, render=True)
    Path(sys.argv[4]).write_text(json.dumps(rows))
    r = [x for x in rows if x["diff"] >= 0 and x["t"] > 8]
    v = np.array([x["v"] for x in r]); p = np.array([x["v_pred"] for x in r]); d = np.array([x["diff"] for x in r])
    for name, m in (("parado v<1", v < 1), ("lento 1-5", (v >= 1) & (v < 5)), ("medio 5-15", (v >= 5) & (v < 15)), ("rápido >15", v >= 15)):
        if m.sum():
            print(f"{name:12s} n={m.sum():4d} | v_pred p10/50/90 {np.percentile(p[m],10):5.1f} {np.percentile(p[m],50):5.1f} {np.percentile(p[m],90):5.1f} max {p[m].max():5.1f} | diff p10/50/90 {np.percentile(d[m],10):5.2f} {np.percentile(d[m],50):5.2f} {np.percentile(d[m],90):5.2f} max {d[m].max():5.2f}")
    # rachas de parado
    run = 0; runs = []
    for x in r:
        if x["v"] < 1: run += 1
        else:
            if run: runs.append(run)
            run = 0
    if run: runs.append(run)
    print("rachas de parado (decisiones a 15 Hz):", runs, "| rescates en t =", resc)
