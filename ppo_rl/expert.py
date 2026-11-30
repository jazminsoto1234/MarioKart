"""Experto con estado privilegiado entrenado por RL (PPO) en el simulador sin render.

Es una política RESIDUAL sobre el profesor programado (ppo_rl/teacher.py):

    steer = clip(steer_prof + Δsteer)      lon = clip(lon_prof + Δlon)
    drift ~ Bernoulli(σ(4,5·(2·drift_prof − 1) + z_drift))    (ídem nitro)
    fire / look_back: reglas del profesor

Con la red a cero es exactamente el profesor, así que el RL empieza a su nivel y solo aprende
correcciones (línea, frenada, cuándo derrapar para el mini-turbo, nitro, recoger ítems).
Recompensa = metros avanzados. Después sirve de profesor del DAgger (misma interfaz `act`).

    python -m ppo_rl.expert train --run expert1 [--until 09:30]     # reanuda solo desde el checkpoint
    python -m ppo_rl.teacher_eval --expert runs/ppo_rl/expert1/expert.pt --karts 8 --laps 3 ...

Los actores (procesos) llevan una copia de la red en NumPy y simulan por su cuenta; el proceso
principal solo hace la actualización de PPO. Sin render: ~70 MB de RAM por actor.
"""
from __future__ import annotations

from collections import deque
from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import time

import numpy as np

from .features import drop_look_back, find_kart, policy_to_env
from .teacher import Teacher, TeacherParams

REPEAT = 4
START_TICK = 246
STUCK_S, STUCK_M, COOLDOWN_S = 2.5, 1.5, 3.0
KAP_AT = (2, 6, 10, 15, 20, 28, 36, 46, 58, 72, 90)
PTS_AT = (10, 20, 35, 55)
WID_AT = (0, 20, 50)
N_ITEMS, N_RIVALS = 3, 2
OBS_DIM = 15 + len(KAP_AT) + 2 * len(PTS_AT) + len(WID_AT) + 4 + 5 * N_ITEMS + 4 * N_RIVALS
I_TEACHER = 15 + len(KAP_AT) + 2 * len(PTS_AT) + len(WID_AT)      # índice de [steer, lon, drift, nitro] del profesor
LOGIT_BIAS = 4.5
GOOD_ITEMS, BAD_ITEMS = (0, 2, 3), (1, 4)       # caja, nitro grande/pequeño · plátano, chicle


def expert_obs(state: dict, slot: int, teacher: Teacher, base: np.ndarray) -> np.ndarray:
    """Observación del experto. Requiere que `teacher.act` se haya llamado en este estado."""
    c = teacher.ctx
    k, loc, fwd, right, v = c["k"], c["loc"], c["fwd"], c["right"], c["v"]
    pts, wid, kap, head = c["pts"], c["wid"], c["kap"], c["head"]
    m = len(pts)
    v_lat = float(c["vel"] @ right)
    yaw = float(np.asarray(k.get("angular_velocity", [0, 0, 0]))[1])
    herr = float(np.arctan2(fwd[0], fwd[1]) - head[0])
    o = [v / 30.0, v_lat / 10.0, yaw / 3.0, (c["skf"] - 1.0) / 1.5, float(c["skidding"]),
         min(c["skid_steps"], 60) / 30.0, min(c["energy"], 20.0) / 10.0, float(not k.get("jumping")),
         float(np.clip(c["lat_now"], -2, 2)), float(np.sin(herr)), float(np.cos(herr)),
         float(bool(k.get("is_on_road", True))), (float(k.get("speed") or 0.0) - 25.0) / 10.0,
         min(c["v_allow"], 60.0) / 30.0, c["kmax"] * 10.0]
    o += [float(np.clip(kap[min(i, m - 1)] * 20.0, -2, 2)) for i in KAP_AT]
    for i in PTS_AT:
        rel = pts[min(i, m - 1)] - loc
        o += [float(rel @ right) / 10.0, float(rel @ fwd) / 50.0]
    o += [float(wid[min(i, m - 1)]) / 20.0 for i in WID_AT]
    o += [float(base[0]), float(base[1]), float(base[2]), float(base[4])]
    items = []
    for it in state.get("items", []):
        rel = np.asarray(it["location"], np.float64)[[0, 2]] - loc
        fw, lat = float(rel @ fwd), float(rel @ right)
        if 1.0 < fw < 40.0 and abs(lat) < 12.0:
            items.append((fw, lat, int(it.get("type") or 0)))
    items.sort()
    for fw, lat, typ in items[:N_ITEMS]:
        o += [lat / 10.0, fw / 40.0, float(typ in GOOD_ITEMS), float(typ in BAD_ITEMS), 1.0]
    o += [0.0] * (5 * (N_ITEMS - min(len(items), N_ITEMS)))
    riv = []
    for r in state["karts"]:
        if r["id"] == slot:
            continue
        rel = np.asarray(r["location"], np.float64)[[0, 2]] - loc
        d = float(np.hypot(*rel))
        if d < 25.0:
            rv = np.asarray(r["velocity"], np.float64)[[0, 2]]
            riv.append((d, float(rel @ right) / 10.0, float(rel @ fwd) / 25.0, float((rv - c["vel"]) @ fwd) / 20.0))
    riv.sort()
    for _, a, b, d in riv[:N_RIVALS]:
        o += [a, b, d, 1.0]
    o += [0.0] * (4 * (N_RIVALS - min(len(riv), N_RIVALS)))
    return np.nan_to_num(np.asarray(o, np.float32), nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------- red en NumPy (actores y despliegue)

class NumpyPolicy:
    def __init__(self, w: dict):
        self.w = {k: np.asarray(v, np.float32) for k, v in w.items()}

    def forward(self, obs: np.ndarray):
        w = self.w
        h = np.tanh(obs @ w["pi.0.weight"].T + w["pi.0.bias"])
        h = np.tanh(h @ w["pi.2.weight"].T + w["pi.2.bias"])
        out = h @ w["head.weight"].T + w["head.bias"]
        bias = LOGIT_BIAS * (2.0 * obs[..., [I_TEACHER + 2, I_TEACHER + 3]] - 1.0)
        return out[..., :2], out[..., 2:] + bias, w["log_std"]


def combine(base: np.ndarray, res: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Acción de política (6): profesor + residuo."""
    a = base.copy()
    a[0] = np.clip(base[0] + res[0], -1, 1)
    a[1] = np.clip(base[1] + res[1], -1, 1)
    a[2], a[4] = float(bins[0]), float(bins[1])
    if a[2] > 0.5 and abs(a[0]) < 1e-3:          # el motor decide el lado del derrape por el signo del giro
        a[0] = 1e-3 if base[0] >= 0 else -1e-3
    return a


class ExpertPolicy:
    """Misma interfaz que Teacher (act(state, slot) → acción de 6): sirve en teacher_eval y dagger."""

    def __init__(self, track: dict, ckpt: dict | str | Path, name: str | None = None):
        if not isinstance(ckpt, dict):
            if str(ckpt).endswith(".npz"):       # sin torch: carga rápida en los procesos de evaluación
                z = np.load(ckpt, allow_pickle=False)
                ckpt = {"teacher_params": json.loads(str(z["teacher_params"])),
                        "numpy": {k: z[k] for k in z.files if k != "teacher_params"}}
            else:
                import torch
                ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.teacher = Teacher(track, dict(ckpt["teacher_params"]), name)
        self.net = NumpyPolicy(ckpt["numpy"])

    def act(self, state: dict, slot: int) -> np.ndarray:
        base = self.teacher.act(state, slot)
        mu, logits, _ = self.net.forward(expert_obs(state, slot, self.teacher, base))
        return combine(base, mu, logits > 0)


# ---------------------------------------------------------------- actor (un proceso, un simulador)

def _actor(conn, actor_id: int, cfg: dict):
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl+C lo gestiona el proceso principal (guarda y cierra)
    from .fastsim import FastRace
    from .vec_env import DRIVING_PHASES, start_action
    rng = np.random.default_rng(cfg["seed"] + 1000 * actor_id)
    tracks, weights = cfg["tracks"], np.asarray(cfg["weights"], np.float64)
    race = teacher = None
    ep: dict = {}

    def new_episode():
        nonlocal race, teacher, ep
        if race is not None:
            race.close()
        solo = actor_id < cfg["solo_actors"]
        karts = 1 if solo else int(rng.choice(cfg["race_karts"]))
        track = str(rng.choice(tracks, p=weights / weights.sum()))
        slot = int(rng.integers(0, karts))
        laps = 1 if solo else int(rng.choice(cfg["race_laps"]))
        race = FastRace(track, num_karts=karts, laps=laps, difficulty=2, reverse=bool(rng.random() < cfg["reverse_prob"]),
                        seed=int(rng.integers(0, 2 ** 31 - 1)), slot=slot, kart="tux")
        teacher = Teacher(race.track, dict(cfg["teacher_params"]), track)
        tick, state = 0, race.state()
        while state["phase"] not in DRIVING_PHASES and tick < 900:
            race.step(start_action(tick, START_TICK))
            tick += 1
            state = race.state()
        ep = dict(track=track, karts=karts, laps=laps, slot=slot, state=state, t=0.0, hist=deque(), last_rescue=-1e9,
                  ret=0.0, steps=0, rescues=0, drift=0, off=0, v=0.0, max_t=cfg["solo_seconds"] if solo else cfg["race_seconds"],
                  dist0=float(find_kart(state, slot)["overall_distance"]))

    def observe():
        base = teacher.act(ep["state"], ep["slot"])
        return expert_obs(ep["state"], ep["slot"], teacher, base), base

    new_episode()
    obs, base = observe()
    while True:
        msg = conn.recv()
        if msg is None:
            break
        weights_np, T = msg
        net = NumpyPolicy(weights_np)
        O = np.zeros((T + 1, OBS_DIM), np.float32)
        A = np.zeros((T, 4), np.float32)
        LP = np.zeros(T, np.float32)
        R = np.zeros(T, np.float32)
        D = np.zeros(T, np.float32)
        episodes = []
        for t in range(T):
            mu, logits, log_std = net.forward(obs)
            std = np.exp(log_std)
            res = mu + std * rng.standard_normal(2).astype(np.float32)
            p = 1.0 / (1.0 + np.exp(-logits))
            bins = (rng.random(2) < p).astype(np.float32)
            lp = float(np.sum(-0.5 * ((res - mu) / std) ** 2 - log_std - 0.9189385)
                       + np.sum(np.log(np.where(bins > 0.5, p, 1 - p) + 1e-8)))
            O[t], A[t], LP[t] = obs, np.concatenate([res, bins]), lp
            act = combine(base, res, bins)

            slot = ep["slot"]
            k = find_kart(ep["state"], slot)
            before = float(k["overall_distance"])
            rescue = False
            h = ep["hist"]
            h.append((ep["t"], before))
            while h and ep["t"] - h[0][0] > STUCK_S:
                h.popleft()
            if (ep["t"] - ep["last_rescue"] > COOLDOWN_S + STUCK_S and h and ep["t"] - h[0][0] > STUCK_S * 0.9
                    and h[-1][1] - h[0][1] < STUCK_M):
                rescue, ep["last_rescue"] = True, ep["t"]
                h.clear()
                ep["rescues"] += 1
            env_a = policy_to_env(act, rescue=rescue)
            for r in range(REPEAT):
                a = env_a if r == 0 else {**env_a, "rescue": False}
                race.step(drop_look_back(a) if r >= REPEAT // 2 else a)
            ep["t"] += REPEAT / 60.0
            state = race.state()
            ep["state"] = state
            k = find_kart(state, slot)
            prog = float(np.clip(float(k["overall_distance"]) - before, -3.0, 4.0))
            rew = cfg["reward_scale"] * prog - (cfg["rescue_penalty"] if rescue else 0.0)
            finished = bool(k["has_finished_race"])
            if finished and ep["karts"] > 1:
                rew += cfg["rank_bonus"] * (ep["karts"] - int(k["position"])) / (ep["karts"] - 1)
            done = finished or ep["t"] >= ep["max_t"] or not race.running
            ep["ret"] += rew
            ep["steps"] += 1
            ep["drift"] += int(act[2] > 0.5)
            ep["off"] += int(not k["is_on_road"])
            ep["v"] += float(k.get("speed") or 0.0)
            R[t], D[t] = rew, float(done)
            if done:
                n = max(ep["steps"], 1)
                episodes.append(dict(track=ep["track"], karts=ep["karts"], laps=ep["laps"], finished=finished,
                                     time=float(k["finish_time"]) if finished else ep["t"], rank=int(k["position"]),
                                     ret=ep["ret"], rescues=ep["rescues"], drift=ep["drift"] / n, off=ep["off"] / n,
                                     v=ep["v"] / n, meters=float(k["overall_distance"]) - ep["dist0"], secs=ep["t"]))
                new_episode()
            obs, base = observe()
        O[T] = obs
        conn.send((O, A, LP, R, D, episodes))
    if race is not None:
        race.close()
    conn.close()


# ---------------------------------------------------------------- aprendizaje (PPO)

def train(args):
    import torch
    import torch.nn as nn
    from .session import Session, load_checkpoint, save_checkpoint
    from .config import load_config

    torch.set_num_threads(2)
    base_cfg = load_config("ppo_rl/configs/main.yaml")
    base_cfg.run_name = args.run
    if args.until:
        base_cfg.session.until = args.until
    run_dir = base_cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = nn.Sequential(nn.Linear(OBS_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh())
            self.head = nn.Linear(256, 4)
            self.vf = nn.Sequential(nn.Linear(OBS_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))
            self.log_std = nn.Parameter(torch.tensor([args.log_std_steer, args.log_std_lon]))
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def dist(self, obs):
            out = self.head(self.pi(obs))
            bias = LOGIT_BIAS * (2.0 * obs[:, [I_TEACHER + 2, I_TEACHER + 3]] - 1.0)
            return out[:, :2], out[:, 2:] + bias

        def logp_ent(self, obs, act):
            mu, logits = self.dist(obs)
            log_std = self.log_std.clamp(-3.5, 0.0)
            lp_c = (-0.5 * ((act[:, :2] - mu) / log_std.exp()) ** 2 - log_std - 0.9189385).sum(-1)
            lp_b = -nn.functional.binary_cross_entropy_with_logits(logits, act[:, 2:], reduction="none").sum(-1)
            p = torch.sigmoid(logits)
            ent_b = nn.functional.binary_cross_entropy_with_logits(logits, p, reduction="none").sum(-1)
            return lp_c + lp_b, (log_std + 1.4189385).sum().expand_as(lp_c), ent_b

        def numpy_weights(self):
            sd = self.state_dict()
            out = {k: sd[k].detach().cpu().numpy() for k in ("pi.0.weight", "pi.0.bias", "pi.2.weight", "pi.2.bias",
                                                               "head.weight", "head.bias")}
            out["log_std"] = self.log_std.detach().clamp(-3.5, 0.0).cpu().numpy()
            return out

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    it, steps, best = 0, 0, None
    ckpt = load_checkpoint(run_dir, "last.pt", "cpu")
    if ckpt:
        net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        it, steps, tparams = ckpt["iter"], ckpt["steps"], ckpt["teacher_params"]
        print(f"[expert] Reanudando: iter {it}, {steps:,} pasos", flush=True)
    else:
        tparams = json.loads(Path(args.teacher).read_text())
        print(f"[expert] Profesor base: {args.teacher}", flush=True)

    tracks = list(base_cfg.env.train_tracks)
    cfg = dict(seed=args.seed + it, tracks=tracks, weights=[float(base_cfg.env.track_weights.get(t, 1.0)) for t in tracks],
               teacher_params=tparams, solo_actors=args.solo_actors, race_karts=[8], race_laps=[1, 2],
               reverse_prob=0.15, solo_seconds=200.0, race_seconds=400.0, reward_scale=args.reward_scale,
               rescue_penalty=args.rescue_penalty, rank_bonus=args.rank_bonus)
    ctx = get_context("spawn")
    actors = []

    def spawn(i):
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_actor, args=(child, i, cfg), daemon=True)
        p.start()
        child.close()
        return [p, parent]

    def save():
        state = {"model": net.state_dict(), "optimizer": opt.state_dict(), "iter": it, "steps": steps,
                 "teacher_params": tparams}
        save_checkpoint(state, run_dir, 3)
        torch.save({"numpy": net.numpy_weights(), "teacher_params": tparams, "iter": it, "steps": steps},
                   run_dir / "expert.pt")
        np.savez(run_dir / "expert.tmp.npz", teacher_params=json.dumps(tparams), **net.numpy_weights())
        (run_dir / "expert.tmp.npz").replace(run_dir / "expert.npz")

    log = open(run_dir / "metrics.jsonl", "a", encoding="utf-8")
    recent: deque = deque(maxlen=400)
    with Session(base_cfg.session) as session:
        try:
            actors = [spawn(i) for i in range(args.actors)]
            while not session.should_stop():
                t0 = time.time()
                w = net.numpy_weights()
                for a in actors:
                    a[1].send((w, args.rollout))
                batches = []
                for i, a in enumerate(actors):
                    ok = False
                    try:
                        if a[1].poll(args.actor_timeout):
                            batches.append(a[1].recv())
                            ok = True
                    except (EOFError, OSError):
                        pass
                    if not ok:  # simulador colgado o caído: se reemplaza el actor y se descarta su tanda
                        if session.stop_requested:
                            break
                        print(f"[expert] actor {i} sin respuesta: reinicio", flush=True)
                        a[0].terminate()
                        actors[i] = spawn(i)
                t_col = time.time() - t0
                if not batches:
                    continue
                obs_l, act_l, lp_l, adv_l, ret_l = [], [], [], [], []
                for O, A, LP, R, D, eps in batches:
                    recent.extend(eps)
                    with torch.no_grad():
                        V = net.vf(torch.as_tensor(O)).squeeze(-1).numpy()
                    adv = np.zeros(len(R), np.float32)
                    last = 0.0
                    for t in reversed(range(len(R))):
                        nonterm = 1.0 - D[t]
                        delta = R[t] + args.gamma * V[t + 1] * nonterm - V[t]
                        last = delta + args.gamma * args.lam * nonterm * last
                        adv[t] = last
                    obs_l.append(O[:-1]); act_l.append(A); lp_l.append(LP); adv_l.append(adv); ret_l.append(adv + V[:-1])
                obs = torch.as_tensor(np.concatenate(obs_l))
                act = torch.as_tensor(np.concatenate(act_l))
                lp_old = torch.as_tensor(np.concatenate(lp_l))
                adv = torch.as_tensor(np.concatenate(adv_l))
                ret = torch.as_tensor(np.concatenate(ret_l))
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                n = len(obs)
                kls, stop = [], False
                for _ in range(args.epochs):
                    for idx in torch.randperm(n).split(args.minibatch):
                        lp, ent_c, ent_b = net.logp_ent(obs[idx], act[idx])
                        ratio = (lp - lp_old[idx]).exp()
                        pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * adv[idx]).mean()
                        v_loss = 0.5 * (net.vf(obs[idx]).squeeze(-1) - ret[idx]).pow(2).mean()
                        loss = pg + args.vf_coef * v_loss - args.ent_cont * ent_c.mean() - args.ent_disc * ent_b.mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                        opt.step()
                        kl = float((lp_old[idx] - lp).mean().detach())
                        kls.append(kl)
                        if kl > 1.5 * args.target_kl:
                            stop = True
                            break
                    if stop:
                        break
                it += 1
                steps += n
                m = {"iter": it, "steps": steps, "sps": n / max(time.time() - t0, 1e-6), "collect_s": t_col,
                     "kl": float(np.mean(kls)), "v_loss": float(v_loss), "ret_mean": float(ret.mean()),
                     "log_std": [float(x) for x in net.log_std.detach()], "time": time.time()}
                for name, sel in (("solo", lambda e: e["karts"] == 1), ("race", lambda e: e["karts"] > 1)):
                    g = [e for e in recent if sel(e)]
                    if g:
                        m[f"{name}/n"] = len(g)
                        m[f"{name}/v"] = float(np.mean([e["v"] for e in g]))
                        m[f"{name}/fin"] = float(np.mean([e["finished"] for e in g]))
                        m[f"{name}/resc"] = float(np.mean([e["rescues"] for e in g]))
                        m[f"{name}/drift"] = float(np.mean([e["drift"] for e in g]))
                        m[f"{name}/off"] = float(np.mean([e["off"] for e in g]))
                        if name == "race":
                            m["race/rank"] = float(np.mean([e["rank"] for e in g]))
                            m["race/win"] = float(np.mean([e["rank"] == 1 for e in g]))
                log.write(json.dumps(m) + "\n")
                log.flush()
                if it % args.print_every == 0:
                    print(f"[expert] it {it} {steps:,} pasos | {m['sps']:.0f} sps | kl {m['kl']:.4f} | "
                          f"solo v {m.get('solo/v', 0):.2f} m/s resc {m.get('solo/resc', 0):.2f} drift {m.get('solo/drift', 0):.2f} | "
                          f"carrera v {m.get('race/v', 0):.2f} puesto {m.get('race/rank', 0):.2f} gana {m.get('race/win', 0):.2f} | "
                          f"std {np.exp(m['log_std'][0]):.2f}/{np.exp(m['log_std'][1]):.2f}", flush=True)
                if session.time_to_save() or it % args.save_every == 0:
                    save()
        finally:
            save()
            for a in actors:
                try:
                    a[1].send(None)
                except (OSError, BrokenPipeError):
                    pass
            for a in actors:
                a[0].join(timeout=3)
                if a[0].is_alive():
                    a[0].terminate()
            log.close()
            print("[expert] guardado", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--run", default="expert1")
    t.add_argument("--teacher", default="ppo_rl/teacher_params_v2.json")
    t.add_argument("--until", default=None)
    t.add_argument("--actors", type=int, default=8)
    t.add_argument("--solo-actors", type=int, default=3, help="actores en contrarreloj (el resto, carreras de 8)")
    t.add_argument("--rollout", type=int, default=1024, help="decisiones por actor e iteración")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--minibatch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--gamma", type=float, default=0.995)
    t.add_argument("--lam", type=float, default=0.95)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--target-kl", type=float, default=0.02)
    t.add_argument("--vf-coef", type=float, default=0.5)
    t.add_argument("--ent-cont", type=float, default=0.0005)
    t.add_argument("--ent-disc", type=float, default=0.002)
    t.add_argument("--log-std-steer", type=float, default=-1.9)
    t.add_argument("--log-std-lon", type=float, default=-1.2)
    t.add_argument("--reward-scale", type=float, default=0.03)
    t.add_argument("--rescue-penalty", type=float, default=0.5)
    t.add_argument("--rank-bonus", type=float, default=2.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--actor-timeout", type=float, default=180.0)
    t.add_argument("--print-every", type=int, default=5)
    t.add_argument("--save-every", type=int, default=25)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
