"""Mide cómo conduce una política (o un controlador con estado) pista por pista en el MISMO
entorno que usa PPO: velocidad media, % fuera de pista, rescates, |lateral|.

    python -m ppo_rl.analysis.drive_probe --policy runs/ppo_rl/main/policy.pt --mode det --tag ppo_det
    python -m ppo_rl.analysis.drive_probe --policy runs/ppo_rl/pretrain/bc.pt --mode sample --tag bc_sample
    python -m ppo_rl.analysis.drive_probe --mode script --tag script

Modos: det (acción modal), sample (muestreo, como en el rollout de PPO), script (aim point con
estado privilegiado). Cada pista corre `--seconds` de simulación en 4 simuladores (4 semillas).
Con --frames guarda frames 640x360 del entorno 0 cada 2 s en out/probe_<tag>/<pista>/.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
import torch

from ..config import ScenarioClass, load_config
from ..features import AUX_NAMES, LOOKAHEAD_M
from ..preprocess import FrameStack, make_batch, resize_frames
from ..session import keep_awake
from ..vec_env import VecRace

I_V, I_LAT, I_ROAD = AUX_NAMES.index("v_fwd"), AUX_NAMES.index("lateral"), AUX_NAMES.index("on_road")
LOOK0 = len(AUX_NAMES) + 9          # inicio del bloque look (lat/20, fw/80, w/20) × 7


def script_action(priv: np.ndarray, p: dict) -> np.ndarray:
    """Controlador aim point (UT Austin pystk): apunta a la línea central a `aim_m` metros."""
    n = len(priv)
    out = np.zeros((n, 6), np.float32)
    for i in range(n):
        v = float(priv[i, I_V]) * 30.0
        look = priv[i, LOOK0: LOOK0 + 3 * len(LOOKAHEAD_M)].reshape(-1, 3)
        lat, fw = look[:, 0] * 20.0, look[:, 1] * 80.0
        aim_m = np.clip(p["aim_base"] + p["aim_per_v"] * v, LOOKAHEAD_M[0], LOOKAHEAD_M[-1])
        x = float(np.interp(aim_m, LOOKAHEAD_M, lat))
        z = float(np.interp(aim_m, LOOKAHEAD_M, fw))
        ang = float(np.arctan2(x, max(z, 1.0)))
        # Curvatura próxima: ángulo hacia el punto lejano → velocidad objetivo
        far = float(np.arctan2(lat[5], max(fw[5], 1.0)))
        v_target = p["v_max"] - p["v_curve"] * min(abs(far), 1.0)
        steer = float(np.clip(p["steer_gain"] * ang, -1, 1))
        lon = 1.0 if v < v_target else (-1.0 if v > v_target + p["brake_margin"] else 0.0)
        drift = float(abs(ang) > p["drift_angle"] and v > 12.0)
        nitro = float(abs(ang) < 0.08 and abs(far) < 0.15)
        out[i] = (steer, lon, drift, 0.0, nitro)
    return out


SCRIPT_DEFAULT = dict(aim_base=6.0, aim_per_v=0.55, steer_gain=2.2, drift_angle=0.35,
                      v_max=40.0, v_curve=22.0, brake_margin=4.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--config", default="ppo_rl/configs/main.yaml")
    ap.add_argument("--mode", choices=["det", "sample", "script"], default="det")
    ap.add_argument("--tracks", nargs="*", default=None)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--karts", type=int, default=1)
    ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--items", action="store_true")
    ap.add_argument("--kart", default=None)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--script", default=None, help="JSON con parámetros del controlador")
    args = ap.parse_args()
    keep_awake(True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    if args.mode != "script":
        from ..evaluate import load_policy
        model, cfg = load_policy(args.policy, device)
        run_cfg = load_config(args.config)
        cfg.env = run_cfg.env               # mismo entorno que el entrenamiento actual
        cfg.reward = run_cfg.reward
    else:
        cfg = load_config(args.config)
    if args.kart:
        cfg.env.kart = args.kart
    sp = {**SCRIPT_DEFAULT, **(json.loads(args.script) if args.script else {})}
    o = cfg.obs
    tracks = args.tracks or cfg.env.train_tracks
    scen = ScenarioClass(name="probe", num_karts=[args.karts], difficulty=[args.difficulty], laps=9,
                         reverse_prob=0.0, random_start_slot=True, items=args.items, max_seconds=3000)
    env = VecRace(cfg, tracks=tracks, num_envs=args.envs, seed=777, scenarios=[scen])
    steps = int(args.seconds * o.decision_hz)
    out_dir = Path("ppo_rl/analysis/out") / f"probe_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'pista':22s} {'v m/s':>6s} {'off%':>6s} {'resc/min':>8s} {'|lat|>1%':>8s} {'rew/1k':>8s} "
          f"{'prog/1k':>8s} {'drift%':>6s} {'lon':>5s}")
    try:
        for t in tracks:
            obs = env.reset({"track": t, "reverse": args.reverse, "laps": 9})
            d0 = np.array([inst.summary.distance for inst in env.instances])
            stacker = FrameStack(args.envs, o.frame_stack, o.height, o.width, device)
            stacker.reset(resize_frames(obs["rgb"], o.height, o.width, device))
            acc = dict(off=0, resc=0, lat=0, rew=0.0, prog=0.0, drift=0.0, lon=0.0, v=0.0)
            for s in range(steps):
                if model is None:
                    action = script_action(obs["priv"], sp)
                else:
                    with torch.no_grad():
                        action = model.act(make_batch(stacker.buf, obs, device),
                                           deterministic=args.mode == "det")[0].cpu().numpy()
                obs, rew, term, trunc, infos = env.step(action)
                stacker.push(resize_frames(obs["rgb"], o.height, o.width, device))
                priv = obs["priv"]
                acc["off"] += int((priv[:, I_ROAD] < 0.5).sum())
                acc["lat"] += int((np.abs(priv[:, I_LAT]) > 1.0).sum())
                acc["v"] += float(priv[:, I_V].sum()) * 30.0
                acc["resc"] += sum(int(i.get("rescued", False)) for i in infos)
                acc["rew"] += float(rew.sum())
                acc["drift"] += float((action[:, 2] > 0.5).sum())
                acc["lon"] += float(np.clip(action[:, 1], -1, 1).sum())
                if args.frames and s % (2 * o.decision_hz) == 0:
                    from PIL import Image
                    (out_dir / t).mkdir(exist_ok=True)
                    Image.fromarray(obs["rgb"][0]).save(out_dir / t / f"{s:05d}.jpg", quality=85)
            n = steps * args.envs
            dist = np.array([inst.summary.distance for inst in env.instances]) - d0
            # v = media de la velocidad hacia delante (overall_distance salta una vuelta al cruzar la salida)
            row = dict(track=t, v=acc["v"] / n, dist=float(dist.mean()), off=acc["off"] / n,
                       resc_min=acc["resc"] / args.envs / (args.seconds / 60), lat_out=acc["lat"] / n,
                       rew_1k=1000 * acc["rew"] / n, drift=acc["drift"] / n, lon=acc["lon"] / n)
            rows.append(row)
            print(f"{t:22s} {row['v']:6.1f} {100 * row['off']:6.1f} {row['resc_min']:8.1f} "
                  f"{100 * row['lat_out']:8.1f} {row['rew_1k']:8.1f} {'':>8s} {100 * row['drift']:6.1f} "
                  f"{row['lon']:5.2f}", flush=True)
    finally:
        env.close()
    if rows:
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "track"}
        print(f"{'MEDIA':22s} {mean['v']:6.1f} {100 * mean['off']:6.1f} {mean['resc_min']:8.1f} "
              f"{100 * mean['lat_out']:8.1f} {mean['rew_1k']:8.1f}")
        (out_dir / "summary.json").write_text(json.dumps(dict(args=vars(args), rows=rows, mean=mean), indent=1))


if __name__ == "__main__":
    main()
