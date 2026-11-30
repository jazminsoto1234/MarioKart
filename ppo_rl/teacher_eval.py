"""Evalúa y afina el profesor en el simulador sin render (ppo_rl.fastsim).

    # Vuelta en solitario en las 20 pistas (y en reversa)
    python -m ppo_rl.teacher_eval --karts 1 --laps 1
    # Carreras de competencia: 8 karts, Expert, 3 vueltas, varios puestos de salida
    python -m ppo_rl.teacher_eval --karts 8 --laps 3 --seeds 1 2 --slots 0 3 7
    # Referencia: la IA del juego conduciendo nuestro kart
    python -m ppo_rl.teacher_eval --karts 8 --laps 3 --ai
    # Afinar parámetros (estrategia evolutiva simple) y guardarlos
    python -m ppo_rl.teacher_eval --tune 40 --out ppo_rl/teacher_params.json
"""
from __future__ import annotations

from collections import deque
from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import time

import numpy as np

from .config import load_config
from .features import SkidTracker, drop_look_back, policy_to_env, find_kart
from .teacher import Teacher, TeacherParams
from .vec_env import DRIVING_PHASES, start_action

REPEAT = 4            # 60 Hz / 15 Hz: igual que el alumno
START_TICK = 246
STUCK_S, STUCK_M, COOLDOWN_S = 2.5, 1.5, 3.0


def run_episode(spec: dict) -> dict:
    """Una carrera. spec: track, reverse, karts, laps, seed, slot, params, ai, max_seconds, kart."""
    from .fastsim import FastRace
    n_riv = int(spec.get("rivals") or 0)
    riv_slots = [s for s in range(4) if s != spec["slot"]][:n_riv]       # como la liga: agentes en los puestos 0-3
    race = FastRace(spec["track"], num_karts=spec["karts"], laps=spec["laps"], difficulty=spec.get("difficulty", 2),
                    reverse=spec.get("reverse", False), seed=spec["seed"], slot=spec["slot"],
                    kart=spec.get("kart", "tux"), ai_player=spec.get("ai", False), extra_slots=riv_slots)
    slot, ai = spec["slot"], spec.get("ai", False)
    try:
        if ai:
            teacher = None
        elif spec.get("profile"):
            from .rivals import Rival
            teacher = None
            driver = Rival(race.track, spec["track"], slot, np.random.default_rng(spec["seed"] + 77), spec["profile"])
        elif spec.get("expert"):
            from .expert import ExpertPolicy
            teacher = ExpertPolicy(race.track, spec["expert"], spec["track"])
        else:
            teacher = Teacher(race.track, spec.get("params") or {}, spec["track"])
        from .rivals import Rival
        rrng = np.random.default_rng(spec["seed"] * 131 + slot)
        rivals = {s: Rival(race.track, spec["track"], s, rrng) for s in race.extra_slots}
        tick = 0
        state = race.state()
        while state["phase"] not in DRIVING_PHASES and tick < 900:
            sa = start_action(tick, START_TICK)
            race.step(None if ai else sa, {s: sa for s in rivals})
            tick += 1
            state = race.state()
        go_tick = tick
        hist: deque = deque()
        tracker = SkidTracker() if spec.get("tracker") else None
        sigma, wob = float(spec.get("noise") or 0.0), 0.0
        nrng = np.random.default_rng(spec["seed"] * 977 + slot)
        last_rescue = -1e9
        steps = off = rescues = drift = nitro = 0
        v_sum = 0.0
        max_ticks = int(spec.get("max_seconds", 400) * 60)
        k = find_kart(state, slot)
        while race.running and not k["has_finished_race"] and tick - go_tick < max_ticks:
            t = (tick - go_tick) / 60.0
            rescue = False
            extra = {s: r.act(state) for s, r in rivals.items()}
            if spec.get("profile"):
                env_a = driver.act(state)
            elif not ai:
                hist.append((t, float(k["overall_distance"])))
                while hist and t - hist[0][0] > STUCK_S:
                    hist.popleft()
                if (t - last_rescue > COOLDOWN_S + STUCK_S and hist and t - hist[0][0] > STUCK_S * 0.9
                        and hist[-1][1] - hist[0][1] < STUCK_M):
                    rescue, last_rescue = True, t
                    hist.clear()
                    rescues += 1
                a = teacher.act(state, slot)
                noisy = False
                drift += int(a[2] > 0.5)
                nitro += int(a[4] > 0.5)
                if tracker is not None:      # como lo ejecutará el alumno: giro deseado + SkidTracker
                    a = a.copy()
                    if sigma > 0:            # temblor de volante como el error del alumno (AR(1), var. σ²)
                        wob = 0.8 * wob + 0.6 * float(nrng.normal(0.0, sigma))
                        a[0] = float(np.clip(teacher.ctx["steer_frac"] + wob, -1, 1))
                        env_a = policy_to_env(a, rescue=rescue, tracker=tracker)
                        noisy = True
                    if not noisy:
                        a[0] = (teacher.teacher if spec.get("expert") else teacher).ctx["steer_frac"]
                if not noisy:
                    env_a = policy_to_env(a, rescue=rescue, tracker=tracker)
            for r in range(REPEAT):
                ex = extra if r == 0 else {s: {**a, "rescue": False} for s, a in extra.items()}
                if ai:
                    race.step(None, ex)
                else:
                    step_a = env_a if r == 0 else {**env_a, "rescue": False}
                    race.step(drop_look_back(step_a) if r >= REPEAT // 2 else step_a, ex)
                tick += 1
            state = race.state()
            k = find_kart(state, slot)
            steps += 1
            off += int(not k["is_on_road"])
            vel = np.asarray(k["velocity"], np.float64)
            v_sum += float(np.hypot(vel[0], vel[2]))
        finished = bool(k["has_finished_race"])
        secs = (tick - go_tick) / 60.0
        length = float(race.track["length"])
        total = length * spec["laps"]
        done = float(np.clip(float(k["overall_distance"]), 0, total))
        # tiempo equivalente: si no terminó, lo que falta a 8 m/s (penaliza sin ser infinito)
        t_eq = float(k["finish_time"]) if finished else secs + (total - done) / 8.0
        bots = sorted(float(x["finish_time"]) for x in state["karts"] if x["id"] != slot and x["has_finished_race"])
        return dict(track=spec["track"], reverse=spec.get("reverse", False), seed=spec["seed"], slot=slot,
                    finished=finished, time=t_eq, rank=int(k["position"]), n=spec["karts"],
                    v=v_sum / max(steps, 1), off=off / max(steps, 1), rescues=rescues,
                    drift=drift / max(steps, 1), nitro=nitro / max(steps, 1), length=length,
                    best_bot=bots[0] if bots else None, kart=race.kart)
    finally:
        race.close()


EPISODE_TIMEOUT = 150.0


def run_many(pool, specs: list[dict]) -> list[dict]:
    """Cada carrera en un proceso nuevo (maxtasksperchild=1) con timeout: una carrera que cuelga
    el motor cuenta como no terminada en vez de bloquear todo."""
    jobs = [pool.apply_async(run_episode, (s,)) for s in specs]
    rows = []
    t_end = None
    for s, j in zip(specs, jobs):
        try:
            rows.append(j.get(timeout=EPISODE_TIMEOUT if t_end is None else max(t_end - time.time(), 5)))
        except Exception as e:    # timeout o caída del motor
            print(f"[eval] {s['track']} rev={s.get('reverse')} seed={s['seed']}: {type(e).__name__}", flush=True)
            rows.append(dict(track=s["track"], reverse=s.get("reverse", False), seed=s["seed"], slot=s["slot"],
                             finished=False, time=1000.0, rank=s["karts"], n=s["karts"], v=0.0, off=1.0,
                             rescues=50, drift=0.0, nitro=0.0, length=1000.0, best_bot=None, kart=None))
    return rows


def make_specs(tracks, args, params=None, reverse=None) -> list[dict]:
    specs = []
    for t in tracks:
        for rev in ([False, True] if reverse is None else [reverse]):
            for seed in args.seeds:
                for slot in args.slots:
                    specs.append(dict(track=t, reverse=rev, karts=args.karts, laps=args.laps, seed=seed,
                                      slot=min(slot, args.karts - 1), params=params, ai=args.ai,
                                      expert=getattr(args, "expert", None), tracker=args.tracker,
                                      rivals=args.rivals, profile=args.profile, noise=args.noise,
                                      max_seconds=args.max_seconds, kart=args.kart, difficulty=args.difficulty))
    return specs


def report(rows: list[dict]):
    print(f"{'pista':22s} {'rev':>3s} {'n':>3s} {'fin%':>5s} {'t(s)':>7s} {'v m/s':>6s} {'off%':>5s} {'resc':>5s} "
          f"{'drift%':>6s} {'puesto':>6s} {'gana%':>6s} {'vs mejor bot':>12s}")
    keys = sorted({(r["track"], r["reverse"]) for r in rows})
    for t, rev in keys:
        g = [r for r in rows if r["track"] == t and r["reverse"] == rev]
        gap = [r["time"] - r["best_bot"] for r in g if r["best_bot"] is not None]
        print(f"{t:22s} {'R' if rev else '':>3s} {len(g):3d} {100 * np.mean([r['finished'] for r in g]):5.0f} "
              f"{np.mean([r['time'] for r in g]):7.1f} {np.mean([r['v'] for r in g]):6.1f} "
              f"{100 * np.mean([r['off'] for r in g]):5.1f} {np.mean([r['rescues'] for r in g]):5.1f} "
              f"{100 * np.mean([r['drift'] for r in g]):6.1f} {np.mean([r['rank'] for r in g]):6.2f} "
              f"{100 * np.mean([r['rank'] == 1 for r in g]):6.0f} "
              f"{(np.mean(gap) if gap else float('nan')):+12.1f}")
    print(f"{'TOTAL':22s} {'':>3s} {len(rows):3d} {100 * np.mean([r['finished'] for r in rows]):5.0f} "
          f"{np.mean([r['time'] for r in rows]):7.1f} {np.mean([r['v'] for r in rows]):6.1f} "
          f"{100 * np.mean([r['off'] for r in rows]):5.1f} {np.mean([r['rescues'] for r in rows]):5.1f} "
          f"{100 * np.mean([r['drift'] for r in rows]):6.1f} {np.mean([r['rank'] for r in rows]):6.2f} "
          f"{100 * np.mean([r['rank'] == 1 for r in rows]):6.0f}")


REF: dict = {}


def load_ref(path):
    """Tiempos de la IA del juego (teacher_eval --ai --save) por (pista, sentido)."""
    if path and Path(path).exists():
        for r in json.loads(Path(path).read_text()):
            REF[(r["track"], bool(r["reverse"]))] = r["time"]


def score(rows: list[dict]) -> float:
    """Menor es mejor. Con referencia: tiempo medio relativo a la IA del juego en %
    (100 = igual de rápido); sin ella, s por metro. + castigo por rescates."""
    rel = []
    for r in rows:
        ref = REF.get((r["track"], bool(r["reverse"])))
        rel.append(100 * r["time"] / ref if ref else 100 * r["time"] / r["length"] * 20)
    # tope por carrera: una pista que falla (no termina) no debe dominar la media
    return float(np.mean(np.minimum(rel, 150.0)) + 0.5 * np.mean([min(r["rescues"], 4) for r in rows]))


BOUNDS = dict(aim_base=(3, 12), aim_per_v=(0.15, 1.0), steer_gain=(0.6, 4.0), apex=(0.0, 0.9),
              apex_kappa=(0.008, 0.08), lat_acc=(12, 90), brake_dec=(6, 30), brake_margin=(0.5, 8),
              horizon_s=(1.0, 3.5), drift_on=(0.4, 1.6), drift_off=(0.1, 0.8), drift_min_v=(8, 22),
              nitro_steer=(0.1, 0.9), edge_gain=(0.0, 2.0), width_margin=(0.5, 3.5),
              skid_window_s=(0.7, 2.0), skid_start_frac=(0.12, 0.7), skid_min_frac=(-0.1, 0.3),
              skid_hold_frac=(0.0, 0.4), collect_reach=(0.0, 5.0), collect_range=(10, 35), avoid_margin=(0.0, 2.5))


def tune(pool, tracks, args, params=None):
    """Estrategia evolutiva simple. Con --tune-track afina solo los ajustes de ESA pista
    (params["_tracks"][pista]) y puntúa por tiempo de carrera en vez de por % de la IA."""
    rng = np.random.default_rng(args.tune_seed)
    params = dict(params or {})
    track = args.tune_track
    over = dict(params.get("_tracks") or {})
    best = TeacherParams.from_dict(params, track).as_dict()
    names = list(BOUNDS)
    lo = np.array([BOUNDS[k][0] for k in names])
    hi = np.array([BOUNDS[k][1] for k in names])
    if track:
        tracks = [track]

    def full(c):
        if track:
            return {**params, "_tracks": {**over, track: c}}
        return {**c, **({"_tracks": over} if over else {})}

    def evaluate(cands):
        specs, spans = [], []
        for c in cands:
            s = make_specs(tracks, args, params=full(c), reverse=None if args.both else False)
            spans.append((len(specs), len(specs) + len(s)))
            specs += s
        rows = run_many(pool, specs)
        if track:
            return [float(np.mean([r["time"] + 2.0 * min(r["rescues"], 5) for r in rows[a:b]])) for a, b in spans]
        return [score(rows[a:b]) for a, b in spans]

    best_s = evaluate([best])[0]
    print(f"[tune] inicio: score {best_s:.3f}", flush=True)
    sigma = 0.15
    for it in range(args.tune):
        x = np.array([best[k] for k in names])
        cands = []
        for _ in range(args.pop):
            mask = rng.random(len(names)) < 0.4
            y = np.clip(x + mask * rng.normal(0, sigma, len(names)) * (hi - lo), lo, hi)
            cands.append({**best, **dict(zip(names, map(float, y)))})
        scores = evaluate(cands)
        j = int(np.argmin(scores))
        if scores[j] < best_s:
            best, best_s = cands[j], scores[j]
            sigma = min(sigma * 1.15, 0.3)
            Path(args.out).write_text(json.dumps(full(best), indent=1))
        else:
            sigma = max(sigma * 0.85, 0.03)
        print(f"[tune] it {it + 1}/{args.tune} mejor {best_s:.3f} (gen {min(scores):.3f}, sigma {sigma:.3f})", flush=True)
    return full(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="*", default=None)
    ap.add_argument("--karts", type=int, default=1)
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="*", default=[1])
    ap.add_argument("--slots", type=int, nargs="*", default=[0])
    ap.add_argument("--kart", default="tux")
    ap.add_argument("--max-seconds", type=float, default=400.0)
    ap.add_argument("--reverse", choices=["no", "yes", "both"], default="no")
    ap.add_argument("--ai", action="store_true", help="la IA del juego conduce nuestro kart (referencia)")
    ap.add_argument("--params", default=None, help="JSON de TeacherParams")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--tune", type=int, default=0)
    ap.add_argument("--pop", type=int, default=7)
    ap.add_argument("--both", action="store_true", help="afinar también en reversa")
    ap.add_argument("--tune-seed", type=int, default=0)
    ap.add_argument("--tune-track", default=None, help="afinar solo los ajustes de esta pista (_tracks)")
    ap.add_argument("--out", default="ppo_rl/teacher_params.json")
    ap.add_argument("--save", default=None, help="guardar filas en JSON")
    ap.add_argument("--expert", default=None, help="experto RL (runs/ppo_rl/<run>/expert.npz) en vez del profesor programado")
    ap.add_argument("--rivals", type=int, default=0, help="rivales simulados (ppo_rl/rivals.py) en los puestos 0-3, como en la liga")
    ap.add_argument("--profile", default=None, help="conduce un perfil de rival (novato|medio|fuerte) en vez del profesor")
    ap.add_argument("--noise", type=float, default=0.0, help="temblor de volante σ (requiere --tracker): robustez ante el error del alumno")
    ap.add_argument("--tracker", action="store_true", help="ejecutar con features.SkidTracker (como el alumno)")
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V", help="sobrescribe parámetros del profesor")
    ap.add_argument("--ref", default="ppo_rl/analysis/out/ai_solo.json", help="tiempos de la IA (referencia)")
    args = ap.parse_args()
    load_ref(args.ref)
    tracks = args.tracks or load_config("ppo_rl/configs/main.yaml").env.train_tracks
    params = json.loads(Path(args.params).read_text()) if args.params else None
    if args.set:
        params = {**(params or {}), **{k: float(v) for k, v in (x.split("=") for x in args.set)}}
    t0 = time.time()
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        if args.tune:
            best = tune(pool, tracks, args, params)
            print(json.dumps(best, indent=1))
            return
        reverse = {"no": False, "yes": True, "both": None}[args.reverse]
        rows = run_many(pool, make_specs(tracks, args, params, reverse))
    report(rows)
    print(f"({len(rows)} carreras en {time.time() - t0:.0f} s) score vs IA: {score(rows):.1f} (100 = igual que la IA)")
    if args.save:
        Path(args.save).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
