"""Análisis de las partidas humanas del Drive: quién gana, cómo y qué castiga el juego.

Uso (desde la raíz del proyecto):
    python -m ppo_rl.analysis.analyze_demos data/drive --out ppo_rl/analysis/out --workers 6

Lee solo data.h5 + meta.json (no el video). Estado muestreado a 10 Hz en fases de conducción.
Salidas: episodes.csv (una fila por episodio humano), karts.csv (una fila por kart y carrera,
incluye bots), events.csv (ítems recogidos / attachments / golpes con el rango del kart).
"""
from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

DRIVING = {"GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"}
POWERUP = {0: "nothing", 1: "bubblegum", 2: "cake", 3: "bowling", 4: "zipper", 5: "plunger",
           6: "switch", 7: "swatter", 8: "rubberball", 9: "parachute", 10: "anvil"}
ATTACH = {0: "parachute", 1: "anvil", 2: "bomb", 3: "swatter", 6: "bubblegum_shield", 9: "nothing"}
STRIDE = 6  # ticks → 10 Hz


def _speed(k):
    v = k.get("velocity") or [0, 0, 0]
    return float(np.hypot(v[0], v[2]))


def analyze(path: Path):
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    s = meta["settings"]
    slot = int(meta["human_slot"])
    with h5py.File(path / "data.h5", "r") as f:
        phases = [p.decode("ascii") for p in f["frames/phase"][:]]
        actions = f["actions/value"][:]
        offs = f["privileged/state_offsets"][:]
        raw = f["privileged/state_bytes"][:]
    drive_ticks = [t for t in range(min(len(phases), len(actions))) if phases[t] in DRIVING]
    if len(drive_ticks) < 60:
        return None
    act = actions[drive_ticks]
    ticks = drive_ticks[::STRIDE] + [drive_ticks[-1]]
    states = [json.loads(raw[offs[t]:offs[t + 1]].tobytes()) for t in ticks]
    roster = {r["slot"]: r for r in meta.get("roster", [])}

    def edges(col):
        x = act[:, col] > 0.5
        return int(np.sum(x[1:] & ~x[:-1]) + x[0])

    events, karts = [], []
    n = len(states[0]["karts"])
    prev = {k["id"]: k for k in states[0]["karts"]}
    hist = {k["id"]: {"rank": [], "speed": [], "offroad": [], "lead_t": 0.0, "hits": 0, "items": 0,
                      "rank_q": {}} for k in states[0]["karts"]}
    dt = STRIDE / 60.0
    for i, st in enumerate(states[1:], 1):
        for k in st["karts"]:
            kid, p = k["id"], prev.get(k["id"])
            if p is None or k.get("has_finished_race"):
                prev[kid] = k
                continue
            h = hist[kid]
            rank = int(k.get("position") or 0)
            h["rank"].append(rank)
            h["speed"].append(_speed(k))
            h["offroad"].append(not k.get("is_on_road", True))
            if rank == 1:
                h["lead_t"] += dt
            pu0, pu1 = (p.get("powerup") or {}).get("type", 0), (k.get("powerup") or {}).get("type", 0)
            if pu1 and pu1 != pu0:
                h["items"] += 1
                events.append(dict(ep=meta["episode_id"], kart=kid, human=kid == slot, kind="pickup",
                                   what=POWERUP.get(pu1, pu1), rank=rank, n=n, t=st["time"]))
            a0, a1 = (p.get("attachment") or {}).get("type", 9), (k.get("attachment") or {}).get("type", 9)
            if a1 != 9 and a1 != a0:
                events.append(dict(ep=meta["episode_id"], kart=kid, human=kid == slot, kind="attach",
                                   what=ATTACH.get(a1, a1), rank=rank, n=n, t=st["time"]))
            # Golpe: caída brusca de velocidad sin salto (para el humano además sin freno)
            drop = _speed(p) - _speed(k)
            braking = kid == slot and act[min(i * STRIDE, len(act) - 1), 2] > 0.5
            if drop > 6.0 and not k.get("jumping") and not braking:
                h["hits"] += 1
                events.append(dict(ep=meta["episode_id"], kart=kid, human=kid == slot, kind="hit",
                                   what="speed_drop", rank=rank, n=n, t=st["time"]))
            prev[kid] = k
    final = {k["id"]: k for k in states[-1]["karts"]}
    race_t = max(states[-1]["time"] - states[0]["time"], 1e-6)
    for kid, h in hist.items():
        k = final[kid]
        r = h["rank"] or [int(k.get("position") or 0)]
        q = len(r)
        karts.append(dict(
            ep=meta["episode_id"], track=s["track"], difficulty=s["difficulty"], n=n, laps=s["laps"],
            reverse=s["reverse"], slot=kid, human=kid == slot, kart=k.get("kart_type") or roster.get(kid, {}).get("kart"),
            final_pos=int(k.get("position") or 0), finished=bool(k.get("has_finished_race")),
            finish_time=float(k.get("finish_time") or 0) or None,
            rank_25=r[q // 4], rank_50=r[q // 2], rank_75=r[3 * q // 4],
            mean_speed=float(np.mean(h["speed"])) if h["speed"] else None,
            offroad_frac=float(np.mean(h["offroad"])) if h["offroad"] else None,
            lead_frac=h["lead_t"] / race_t, hits_per_min=h["hits"] / race_t * 60,
            items_per_min=h["items"] / race_t * 60))
    me = next(k for k in karts if k["human"])
    res = meta.get("result") or {}
    ep = dict(
        ep=meta["episode_id"], group=meta.get("group_id"), driver=meta.get("driver_id"), path=str(path),
        track=s["track"], reverse=s["reverse"], difficulty=s["difficulty"], n=n, laps=s["laps"],
        kart=roster.get(slot, {}).get("kart"), start_slot=slot, quality=s.get("quality"),
        finished=bool(res.get("finished")), final_pos=res.get("native_position") or me["final_pos"],
        finish_time=res.get("finish_time"), seconds=len(drive_ticks) / 60.0,
        accel_frac=float(np.mean(act[:, 1] > 0.5)), brake_frac=float(np.mean(act[:, 2] > 0.5)),
        drift_frac=float(np.mean(act[:, 4] > 0.5)), nitro_frac=float(np.mean(act[:, 3] > 0.5)),
        steer_abs=float(np.mean(np.abs(act[:, 0]))),
        fire_per_min=edges(5) / (len(act) / 3600), rescues=edges(6),
        **{f"h_{k}": me[k] for k in ("mean_speed", "offroad_frac", "lead_frac", "hits_per_min",
                                     "items_per_min", "rank_25", "rank_50", "rank_75")})
    return ep, karts, events


def _safe(path):
    try:
        return analyze(path)
    except Exception as e:  # episodio corrupto o incompleto
        return {"error": f"{path}: {type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="ppo_rl/analysis/out")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    paths = sorted({p.parent for p in Path(args.root).rglob("data.h5") if (p.parent / "meta.json").exists()})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eps, karts, events, errors = [], [], [], []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_safe, paths, chunksize=2), 1):
            if r is None:
                continue
            if isinstance(r, dict):
                errors.append(r["error"])
                continue
            eps.append(r[0]); karts += r[1]; events += r[2]
            if i % 50 == 0:
                print(f"[analyze] {i}/{len(paths)}", flush=True)
    for name, rows in (("episodes", eps), ("karts", karts), ("events", events)):
        if rows:
            with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    (out / "errors.txt").write_text("\n".join(errors), encoding="utf-8")
    print(f"[analyze] {len(eps)} episodios, {len(karts)} karts, {len(events)} eventos, {len(errors)} errores → {out}")


if __name__ == "__main__":
    main()
