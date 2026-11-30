"""DAgger (Learning by Cheating, etapa 2): la red de PÍXELES conduce y el profesor con estado
(ppo_rl/teacher.py) etiqueta cada estado que visita con la acción que él habría tomado.

    python -m ppo_rl.dagger --config ppo_rl/configs/dagger.yaml --until 08:30

- Mezcla de control: en cada paso conduce el profesor con prob. β (β decae de β0 a β_min) y
  si no, el alumno (acción modal). Siempre se guarda la etiqueta del profesor.
- Las muestras se acumulan en un buffer circular en RAM (frames 72×128 ×4, uint8) y la red se
  entrena por regresión: MSE en (steer, lon) + BCE en (drift, fire, nitro) + auxiliares.
- Mismo entorno, escenarios, salida programada y preprocesado que PPO y que agent.py: el
  policy.pt resultante se usa igual (ppo_rl/agent_dagger.json).
- Reanudable desde runs/ppo_rl/<run>/last.pt. Con --disk-buffer, tras una parada limpia el buffer también
  continúa (buffer_frames.u8 + buffer_frames.meta.pt); si no, se rellena de nuevo.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import argparse
import json
import time

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from .config import load_config
from .features import ACTION_DIM, ACTION_DIM_BIN, AUX_SLICE
from .model import ActorCritic, load_state_compat, policy_file
from .preprocess import FrameStack, make_batch, resize_frames
from .session import MetricsLogger, Session, load_checkpoint, save_checkpoint
from .expert import ExpertPolicy
from .teacher import Teacher, TeacherParams
from .vec_env import VecRace


class DiskFrames:
    """Frames uint8 en un fichero, con lectura/escritura explícita (sin mapear en memoria: un fichero mapeado
    cuenta como RAM del proceso y dispara el guardián; así solo usa la caché de disco del sistema, que Windows
    libera cuando hace falta)."""

    def __init__(self, path: Path, shape, keep: bool = False):
        self.shape, self.item = shape, int(np.prod(shape[1:]))
        if not (keep and path.exists() and path.stat().st_size == shape[0] * self.item):
            with open(path, "wb") as f:
                f.truncate(shape[0] * self.item)
        self.f = open(path, "r+b", buffering=0)

    def write(self, idx: np.ndarray, frames: np.ndarray):
        for i, fr in zip(idx, frames):
            self.f.seek(int(i) * self.item)
            self.f.write(np.ascontiguousarray(fr).tobytes())

    def read(self, idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(idx), *self.shape[1:]), np.uint8)
        flat = out.reshape(len(idx), -1)
        for j, i in enumerate(idx):
            self.f.seek(int(i) * self.item)
            self.f.readinto(flat[j])
        return out


class Buffer:
    """Buffer circular en RAM. Guarda UN frame por muestra (no el stack entero) y los índices de
    los K frames que forman su stack: 4× menos memoria que guardar el stack (27,6 kB/muestra)."""

    def __init__(self, cap: int, k: int, height: int, width: int, priv_dim: int, num_envs: int,
                 disk_path: Path | None = None):
        self.cap, self.n, self.i, self.k, self.num_envs = cap, 0, 0, k, num_envs
        # Con muchas pistas hace falta un buffer grande (si solo caben 4-6 carreras, la red aprende esas pistas
        # y olvida las demás). Los frames van entonces a un fichero mapeado en disco (SSD), no a la RAM.
        self.on_disk = disk_path is not None
        # Metadatos de una parada limpia anterior: el buffer continúa donde quedó en vez de empezar vacío.
        self.meta_path = disk_path.with_suffix(".meta.pt") if self.on_disk else None
        meta = None
        if self.on_disk and self.meta_path.exists():
            try:
                meta = torch.load(self.meta_path, map_location="cpu", weights_only=False)
                if meta["shape"] != (cap, k, height, width, priv_dim):
                    meta = None
            except Exception as e:
                print(f"[dagger] buffer anterior ilegible ({e}): empieza vacío", flush=True)
                meta = None
        if self.on_disk:
            self.frames = DiskFrames(disk_path, (cap, 3, height, width), keep=meta is not None)
        else:
            self.frames = torch.zeros((cap, 3, height, width), dtype=torch.uint8)
        self.stack_idx = torch.zeros((cap, k), dtype=torch.long)
        self.prev = torch.zeros((cap, ACTION_DIM))
        self.priv = torch.zeros((cap, priv_dim))
        self.mask = torch.zeros((cap, ACTION_DIM_BIN))
        self.label = torch.zeros((cap, ACTION_DIM))
        self.stalled = torch.zeros(cap)
        self.track = torch.zeros(cap, dtype=torch.long)
        self.hist = torch.zeros((num_envs, k), dtype=torch.long)     # posiciones de los últimos K frames por entorno
        self.fresh = torch.ones(num_envs, dtype=torch.bool)          # episodio nuevo: el stack es el frame repetido
        if meta is not None:
            for name in self.META:
                setattr(self, name, meta[name])
            self.n, self.i = meta["n"], meta["i"]
            # Los metadatos se guardan en cada checkpoint; si el proceso murió después, los frames que siguen a
            # `i` son más nuevos que sus etiquetas: esa franja no se muestrea hasta que se reescribe.
            self.stale = min(16384, self.n)
            print(f"[dagger] buffer recuperado: {self.n:,} muestras", flush=True)

    META = ("stack_idx", "prev", "priv", "mask", "label", "stalled", "track")

    stale = 0

    def save_meta(self):
        if not self.on_disk or self.n == 0:
            return
        self.frames.f.flush()
        d = {name: getattr(self, name) for name in self.META}
        d.update(n=self.n, i=self.i, shape=(self.cap, self.k, *self.frames.shape[2:], self.priv.shape[1]))
        tmp = self.meta_path.with_suffix(".tmp")
        torch.save(d, tmp)
        tmp.replace(self.meta_path)

    def add(self, stack, prev, priv, mask, label, stalled, track):
        """stack: (N, 3K, h, w) del FrameStack; solo se guarda su frame más reciente."""
        b = stack.shape[0]
        idx = (self.i + torch.arange(b)) % self.cap
        if self.on_disk:
            self.frames.write(idx.numpy(), stack[:, -3:].cpu().numpy())
        else:
            self.frames[idx] = stack[:, -3:].cpu()
        self.hist = torch.where(self.fresh[:, None], idx[:, None].expand(-1, self.k),
                                torch.cat([self.hist[:, 1:], idx[:, None]], 1))
        self.fresh[:] = False
        self.stack_idx[idx] = self.hist
        self.prev[idx], self.priv[idx] = torch.as_tensor(prev, dtype=torch.float32), torch.as_tensor(priv, dtype=torch.float32)
        self.mask[idx], self.label[idx] = torch.as_tensor(mask, dtype=torch.float32), torch.as_tensor(label, dtype=torch.float32)
        self.stalled[idx] = torch.as_tensor(stalled, dtype=torch.float32)
        self.track[idx] = torch.as_tensor(track, dtype=torch.long)
        self.i = (self.i + b) % self.cap
        self.n = min(self.n + b, self.cap)
        self.stale = max(0, self.stale - b)

    def mark_reset(self, env_ids):
        self.fresh[torch.as_tensor(env_ids, dtype=torch.long)] = True

    def sample(self, bs: int, device):
        if self.n < self.cap:
            idx = torch.randint(0, self.n, (bs,))
        else:   # las muestras más viejas pueden apuntar a frames ya sobrescritos: se excluyen
            guard = self.num_envs * self.k + self.stale
            idx = (self.i + guard + torch.randint(0, self.cap - guard, (bs,))) % self.cap
        if self.on_disk:
            flat = self.stack_idx[idx].reshape(-1).numpy()
            uniq, inv = np.unique(flat, return_inverse=True)        # lecturas ordenadas y sin repetir
            arr = torch.from_numpy(self.frames.read(uniq))[torch.from_numpy(inv)]
            frames = arr.view(bs, self.k, *arr.shape[1:]).flatten(1, 2)
        else:
            frames = self.frames[self.stack_idx[idx]].flatten(1, 2)      # (bs, K, 3, h, w) → (bs, 3K, h, w)
        return {"frames": frames.to(device, non_blocking=True), "prev_action": self.prev[idx].to(device),
                "priv": self.priv[idx].to(device), "mask": self.mask[idx].to(device), "label": self.label[idx].to(device),
                "stalled": self.stalled[idx].to(device), "track": self.track[idx].to(device)}


def dagger_loss(model: ActorCritic, b: dict, aux_coef: float, bin_w: torch.Tensor):
    feat = model.encoder(b["frames"])
    dist = model.dist(feat, b["prev_action"], b["mask"])
    y = b["label"]
    l_cont = F.mse_loss(dist.mu, y[:, :2].clamp(-1, 1), reduction="none")
    l_cont = (l_cont * torch.tensor([2.0, 1.0], device=y.device)).sum(-1).mean()   # el giro pesa doble
    l_bin = F.binary_cross_entropy_with_logits(dist.raw_logits, y[:, 2:], reduction="none")
    # Sin máscara: en el despliegue el agente no sabe si lleva ítem o nitro (solo ve la imagen), así que
    # la red debe aprender también el "no disparar" (la etiqueta del profesor ya es 0 si no hay ítem).
    l_bin = (l_bin * bin_w).sum(-1).mean()
    l_aux = F.mse_loss(model.aux(feat), b["priv"][:, AUX_SLICE])
    stall_logit = model.stall(feat).squeeze(-1)
    track_logit = model.track(feat)
    l_track = F.cross_entropy(track_logit, b["track"])
    l_stall = F.binary_cross_entropy_with_logits(stall_logit, b["stalled"], pos_weight=torch.tensor(3.0, device=feat.device))
    with torch.no_grad():
        steer_mae = (dist.mu[:, 0].clamp(-1, 1) - y[:, 0].clamp(-1, 1)).abs().mean()
        lon_acc = ((dist.mu[:, 1] > 0.5) == (y[:, 1] > 0.5)).float().mean()
        drift_acc = ((dist.raw_logits[:, 0] > 0) == (y[:, 2] > 0.5)).float().mean()
        pos = b["stalled"] > 0.5
        stall_rec = (stall_logit[pos] > 0).float().mean() if pos.any() else torch.tensor(float("nan"))
        stall_fp = (stall_logit[~pos] > 0).float().mean()
        track_acc = (track_logit.argmax(-1) == b["track"]).float().mean()
        # Ítems: de las veces que el profesor dispara, cuántas dispara la red (y cuántas hacia atrás);
        # y con ítem en la mano y el profesor esperando, cuántas dispara la red de más.
        nan = torch.tensor(float("nan"))
        fire_y, back_y, has_item = y[:, 3] > 0.5, y[:, 5] > 0.5, b["mask"][:, 1] > 0.5
        fire_p, back_p = dist.raw_logits[:, 1] > 0, dist.raw_logits[:, 3] > 0
        fire_rec = fire_p[fire_y].float().mean() if fire_y.any() else nan
        back_rec = (fire_p & back_p)[back_y].float().mean() if back_y.any() else nan
        hold = has_item & ~fire_y
        fire_extra = fire_p[hold].float().mean() if hold.any() else nan
    loss = l_cont + l_bin + aux_coef * l_aux + 0.5 * l_stall + 0.2 * l_track
    return loss, dict(l_cont=l_cont.item(), l_bin=l_bin.item(), l_aux=l_aux.item(), steer_mae=steer_mae.item(),
                      lon_acc=lon_acc.item(), drift_acc=drift_acc.item(), l_stall=l_stall.item(),
                      stall_rec=stall_rec.item(), stall_fp=stall_fp.item(), stall_frac=pos.float().mean().item(),
                      track_acc=track_acc.item(), fire_rec=fire_rec.item(), back_rec=back_rec.item(),
                      fire_extra=fire_extra.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="ppo_rl/configs/dagger.yaml")
    ap.add_argument("--until", default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--teacher", default="ppo_rl/teacher_params.json")
    ap.add_argument("--expert", default=None, help="experto RL (expert.npz) como profesor en vez del programado")
    ap.add_argument("--init", default="runs/ppo_rl/pretrain/bc.pt")
    ap.add_argument("--buffer", type=int, default=80000, help="muestras en RAM (27,6 kB cada una)")
    ap.add_argument("--disk-buffer", action="store_true",
                    help="guardar los frames del buffer en disco (runs/.../buffer_frames.u8): permite buffers de cientos de miles")
    ap.add_argument("--envs", type=int, default=0, help="nº de simuladores (0 = el del config); 2 = modo ligero")
    ap.add_argument("--adapt-tracks", type=float, default=0.0,
                    help="factor máximo de peso para las pistas donde el alumno va peor (0 = pesos fijos del config)")
    ap.add_argument("--min-free-gb", type=float, default=0.8, help="RAM libre mínima: por debajo, guarda y sale")
    ap.add_argument("--steps-per-iter", type=int, default=256, help="pasos por entorno por iteración")
    ap.add_argument("--train-per-iter", type=int, default=120, help="minibatches por iteración")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta0", type=float, default=0.6)
    ap.add_argument("--beta-min", type=float, default=0.05)
    ap.add_argument("--beta-decay", type=float, default=0.93)
    ap.add_argument("--aux-coef", type=float, default=0.5)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.envs > 0:
        cfg.ppo.num_envs = args.envs
    if args.until:
        cfg.session.until = args.until
    if args.max_hours:
        cfg.session.max_hours = args.max_hours
    o, run_dir = cfg.obs, cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tparams = json.loads(Path(args.teacher).read_text()) if Path(args.teacher).exists() else {}
    print(f"[dagger] profesor: {tparams}", flush=True)

    model = ActorCritic(cfg).to(device)
    actor_params = [p for n, p in model.named_parameters() if not n.startswith(("critic", "v_head"))]
    opt = torch.optim.Adam(actor_params, lr=args.lr, eps=1e-5)
    it, beta, steps = 0, args.beta0, 0
    ckpt = load_checkpoint(run_dir, "last.pt", device)
    if ckpt:
        grown = load_state_compat(model, ckpt["model"])
        if grown:      # el modelo creció (acción nueva): el estado de Adam ya no encaja
            print(f"[dagger] capas ampliadas: {grown}", flush=True)
        else:
            try:
                opt.load_state_dict(ckpt["optimizer"])
            except ValueError:       # el modelo ganó parámetros (cabeza nueva): Adam empieza de cero
                print("[dagger] optimizador reiniciado (parámetros nuevos)", flush=True)
        it, beta, steps = ckpt["iter"], ckpt["beta"], ckpt["steps"]
        print(f"[dagger] Reanudando: iter {it}, beta {beta:.3f}, {steps:,} pasos", flush=True)
    else:
        init = torch.load(args.init, map_location=device, weights_only=False)
        load_state_compat(model, init["model"])
        print(f"[dagger] Pesos iniciales: {args.init}", flush=True)

    with Session(cfg.session) as session:
        env = VecRace(cfg, seed=4242 + it)
        N = env.num_envs
        buf = Buffer(args.buffer, o.frame_stack, o.height, o.width, env.priv_dim, N,
                     run_dir / "buffer_frames.u8" if args.disk_buffer else None)
        bin_w = torch.tensor([1.0, 1.0, 1.0, 1.0], device=device)      # drift, fire, nitro, look_back
        low_ram = 0
        logger = MetricsLogger(run_dir)
        # Resultado del alumno por pista (puesto; 8 si no termina) en sus últimas carreras → peso de la pista.
        ep_path = run_dir / "episodes.jsonl"
        track_hist: dict[str, deque] = {}
        if ep_path.exists():
            for line in ep_path.read_text(encoding="utf-8").splitlines()[-600:]:
                try:
                    e = json.loads(line)
                    track_hist.setdefault(e["track"], deque(maxlen=6)).append(e["score"])
                except (ValueError, KeyError):
                    pass

        def adapt_tracks():
            if args.adapt_tracks <= 0:
                return
            for t in env.tracks:
                h = track_hist.get(t)
                f = 2.0 if not h else 1.0 + 0.5 * (float(np.mean(h)) - 1.0)     # sin datos aún: probarla pronto
                env.track_factor[t] = 1.0 if t == "lighthouse" else float(np.clip(f, 1.0, args.adapt_tracks))

        adapt_tracks()
        teachers: dict[int, Teacher] = {}

        def teacher_for(inst):
            key = id(inst.track)
            if key not in teachers:
                teachers.clear() if len(teachers) > 4 * N else None
                name = inst.settings.track
                teachers[key] = (ExpertPolicy(inst.track, args.expert, name) if args.expert
                                 else Teacher(inst.track, tparams, name))
            return teachers[key]

        def label_for(inst):
            t = teacher_for(inst)
            a = t.act(inst.snapshot["state"], inst.slot)
            if cfg.env.skid_remap:       # la red predice el giro deseado; el mapa de derrape lo pone SkidTracker
                a[0] = (t.teacher if args.expert else t).ctx["steer_frac"]
            return a

        def checkpoint():
            save_checkpoint({"model": model.state_dict(), "optimizer": opt.state_dict(), "iter": it, "beta": beta,
                             "steps": steps, "config": cfg.as_dict()}, run_dir, cfg.session.keep_checkpoints)
            torch.save(policy_file(model, cfg), run_dir / "policy.pt")
            buf.save_meta()

        try:
            stacker = FrameStack(N, o.frame_stack, o.height, o.width, device)
            obs = env.reset()
            stacker.reset(resize_frames(obs["rgb"], o.height, o.width, device))
            episodes = []
            rng = np.random.default_rng(it)
            tpath = Path(args.teacher)
            t_mtime = tpath.stat().st_mtime if tpath.exists() else None
            while not session.should_stop():
                t0 = time.time()
                if tpath.exists() and tpath.stat().st_mtime != t_mtime:   # el afinado mejoró al profesor
                    try:
                        tparams = json.loads(tpath.read_text())
                        t_mtime = tpath.stat().st_mtime
                        teachers.clear()
                        print(f"[dagger] profesor recargado: {tparams}", flush=True)
                    except (OSError, ValueError) as e:
                        print(f"[dagger] no pude recargar el profesor: {e}", flush=True)
                model.eval()
                agree = []
                for _ in range(args.steps_per_iter):
                    labels = np.stack([label_for(inst) for inst in env.instances])
                    with torch.no_grad():
                        batch = make_batch(stacker.buf, obs, device)
                        batch["mask"] = torch.ones_like(batch["mask"])      # como en agent.py: sin máscara
                        student = model.act(batch, deterministic=True)[0].cpu().numpy()
                    use_t = rng.random(N) < beta
                    action = np.where(use_t[:, None], labels, student)
                    agree.append(np.abs(np.clip(student[:, 0], -1, 1) - np.clip(labels[:, 0], -1, 1)))
                    buf.add(stacker.buf, obs["prev_action"], obs["priv"], obs["mask"], labels, obs["stalled"], obs["track_id"])
                    obs, _, term, trunc, infos = env.step(action)
                    frames = resize_frames(obs["rgb"], o.height, o.width, device)
                    stacker.push(frames)
                    done = np.flatnonzero(term | trunc)
                    if len(done):
                        stacker.reset(frames[torch.as_tensor(done, device=device)], torch.as_tensor(done, device=device))
                        buf.mark_reset(done)
                    episodes += [i["episode"] for i in infos if "episode" in i]
                    steps += N
                t_collect = time.time() - t0
                if episodes:
                    with open(ep_path, "a", encoding="utf-8") as f:
                        for e in episodes:
                            score = float(e["rank"]) if e["finished"] else float(e["num_karts"])
                            track_hist.setdefault(e["track"], deque(maxlen=6)).append(score)
                            f.write(json.dumps({"iter": it, "steps": steps, "track": e["track"], "score": score,
                                                "rank": int(e["rank"]), "finished": bool(e["finished"]),
                                                "time": round(float(e["sim_time"]), 1), "rescues": int(e["rescues"]),
                                                "offroad": round(float(e["offroad_frac"]), 3),
                                                "scenario": e["scenario"]}) + "\n")
                    adapt_tracks()

                model.train()
                stats: dict[str, list] = {}
                for _ in range(max(8, int(args.train_per_iter * min(1.0, buf.n / 60000)))):
                    loss, st = dagger_loss(model, buf.sample(args.batch, device), args.aux_coef, bin_w)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                    opt.step()
                    for k, v in st.items():
                        stats.setdefault(k, []).append(v)
                it += 1
                beta = max(args.beta_min, beta * args.beta_decay)

                m = {f"dagger/{k}": float(np.nanmean(v)) if not np.all(np.isnan(v)) else 0.0 for k, v in stats.items()}
                m.update({"dagger/beta": beta, "dagger/student_steer_gap": float(np.mean(agree)),
                          "perf/sps": args.steps_per_iter * N / max(t_collect, 1e-6), "dagger/buffer": buf.n})
                if episodes:
                    for k in ("finished", "win", "rescues", "offroad_frac", "rank", "return"):
                        m[f"ep/{k}"] = float(np.mean([e[k] for e in episodes]))
                    for sc in {e["scenario"] for e in episodes}:
                        g = [e for e in episodes if e["scenario"] == sc]
                        m[f"finished/{sc}"] = float(np.mean([e["finished"] for e in g]))
                        m[f"win/{sc}"] = float(np.mean([e["win"] for e in g]))
                        m[f"rank/{sc}"] = float(np.mean([e["rank"] for e in g]))
                logger.log(steps, m)
                ep_txt = (f" | ep {len(episodes)} off {m['ep/offroad_frac']:.2f} resc {m['ep/rescues']:.1f} "
                          f"rank {m['ep/rank']:.2f} fin {m['ep/finished']:.2f}") if episodes else ""
                print(f"[dagger] it {it} {steps:,} pasos | β {beta:.2f} | steer_mae {m['dagger/steer_mae']:.3f} "
                      f"gap {m['dagger/student_steer_gap']:.3f} lon_acc {m['dagger/lon_acc']:.2f} "
                      f"drift_acc {m['dagger/drift_acc']:.2f} stall {m['dagger/stall_rec']:.2f}/{m['dagger/stall_fp']:.3f} pista {m['dagger/track_acc']:.2f} | "
                      f"{m['perf/sps']:.0f} sps{ep_txt}", flush=True)
                episodes = []
                if session.time_to_save() or it % 10 == 0:
                    checkpoint()
                if it % 30 == 0 and track_hist:
                    worst = sorted(track_hist.items(), key=lambda kv: -float(np.mean(kv[1])))
                    print("[dagger] pistas (puesto medio reciente): " +
                          " · ".join(f"{t} {np.mean(h):.1f}" for t, h in worst), flush=True)
                free_gb = psutil.virtual_memory().available / 2 ** 30
                low_ram = low_ram + 1 if free_gb < args.min_free_gb else 0
                if low_ram >= 3:
                    print(f"[dagger] RAM libre {free_gb:.2f} GB < {args.min_free_gb} GB: guardo y salgo", flush=True)
                    break
        finally:
            checkpoint()
            env.close()
            logger.close()
            print("[dagger] guardado", flush=True)


if __name__ == "__main__":
    main()
