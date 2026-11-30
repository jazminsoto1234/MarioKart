"""Agente de despliegue para `stk_agent evaluation`: solo usa act(rgb)."""
from collections import deque
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # para importar ppo_rl

from stk_agent import Action  # noqa: E402
from ppo_rl.config import config_from_dict  # noqa: E402
from ppo_rl.features import ACTION_DIM, SkidTracker, drop_look_back, policy_to_env  # noqa: E402
from ppo_rl.model import ActorCritic, load_state_compat  # noqa: E402
from ppo_rl.preprocess import FrameStack, resize_frames  # noqa: E402
from ppo_rl.vec_env import start_action  # noqa: E402


class Agent:
    def __init__(self, config: dict):
        want = config.get("device", "cpu")
        self.device = torch.device(want if want == "cpu" or torch.cuda.is_available() else "cpu")
        try:
            ckpt = torch.load(config["checkpoint"], map_location=self.device, weights_only=False)
        except TypeError:        # PyTorch antiguo: no conoce weights_only
            ckpt = torch.load(config["checkpoint"], map_location=self.device)
        self.cfg = config_from_dict(ckpt["config"])
        self.model = ActorCritic(self.cfg).to(self.device)
        load_state_compat(self.model, ckpt["model"])
        self.model.eval()
        # Especialistas por pista (opcional): el modelo principal reconoce la pista con su cabeza `track`
        # en las primeras decisiones de la carrera y, si hay un especialista para ella, conduce él.
        # Manifiesto: "specialists": {"lighthouse": "policy_lighthouse.pt"} (junto al checkpoint principal).
        self.main_model = self.model
        self.specialists = {}
        self.track_names = list(self.cfg.env.train_tracks) if "track.weight" in ckpt["model"] else []
        loaded = {}      # un mismo fichero puede servir a varias pistas: se carga una vez
        for name, file in (config.get("specialists") or {}).items():
            if name not in self.track_names:
                continue
            if file not in loaded:
                sp = Path(config["checkpoint"]).parent / file
                try:
                    ck = torch.load(sp, map_location=self.device, weights_only=False)
                except TypeError:
                    ck = torch.load(sp, map_location=self.device)
                m = ActorCritic(config_from_dict(ck["config"])).to(self.device)
                load_state_compat(m, ck["model"])
                m.eval()
                loaded[file] = (m, "stall.weight" in ck["model"])
            self.specialists[name] = loaded[file]
        self.detect_steps = int(config.get("detect_decisions", 15))
        self.detect_conf = float(config.get("detect_confidence", 0.8))
        self.detect_max = int(config.get("detect_max_decisions", 300))      # 20 s a 15 Hz
        self.main_stall = "stall.weight" in ckpt["model"]
        self.use_stall = bool(config.get("use_stall", False))
        hz = self.cfg.obs.decision_hz
        self.decide_every = int(config.get("decide_every", 2))      # 30 Hz → 15 Hz
        self.stuck_steps = int(config.get("stuck_seconds", 3.0) * hz)
        self.stuck_diff = float(config.get("stuck_diff", 2.0))      # diferencia media en niveles de gris
        self.warmup_steps = int(config.get("warmup_seconds", 8.0) * hz)
        # Rescate por velocidad estimada: la cabeza auxiliar de la red predice la velocidad desde la
        # imagen; si su media en `slow_seconds` no llega a `slow_speed` m/s, el kart está atascado.
        # Calibrado con ppo_rl/analysis (kart forzado contra el borde): atascado, la red estima
        # 4,5 m/s de mediana (p90 7,3); a más de 15 m/s reales, p10 = 17,6. La ventana de 4 s evita
        # pedir rescate tras una explosión (1,5 s parado y vuelve a acelerar).
        self.slow_steps = int(config.get("slow_seconds", 4.0) * hz)
        self.slow_speed = float(config.get("slow_speed", 6.5))
        # Cabeza `stall` de la red (si el checkpoint la trae entrenada): atascado si lo dice de forma
        # sostenida durante `stall_seconds`.
        # Solo se usa si el manifiesto pone "use_stall": true (tras comprobar que la cabeza está entrenada).
        self.has_stall = bool(config.get("use_stall", False)) and "stall.weight" in ckpt["model"]
        self.stall_steps = int(config.get("stall_seconds", 2.0) * hz)
        # Cuenta atrás: act() se llama cada `ticks_per_call` ticks desde el frame 0 y el GO
        # llega en el tick 301 (intro 3 s + READY 1 s + SET 1 s, medido en el motor).
        # Durante la cuenta atrás se usa la salida programada del entrenamiento (turbo de
        # salida sin penalización) y la red no ve esos frames, igual que en vec_env.
        self.ticks_per_call = int(config.get("ticks_per_call", 2))     # tick_hz 60 / policy_hz 30
        self.go_tick = int(config.get("go_tick", 301))
        self.start_accel_tick = int(config.get("start_accel_tick", self.cfg.env.start_accel_tick))
        self.reset()

    def reset(self):
        self.calls, self.decisions, self.cooldown = 0, 0, 0
        self.first_drive_call = None
        self.stack = None
        self.prev = torch.zeros(1, ACTION_DIM, device=self.device)
        self.action = Action().as_dict()
        self.recent = deque(maxlen=self.stuck_steps)
        self.v_hist = deque(maxlen=self.slow_steps)
        self.stall_run = 0
        self.debug = {}
        self.skid = SkidTracker() if self.cfg.env.skid_remap else None
        self.model = self.main_model
        self.has_stall = self.use_stall and self.main_stall
        self.track_probs = None
        self.track = None

    def act(self, rgb):
        """Nunca lanza: en la liga, un error o un timeout de un agente invalida la carrera entera."""
        try:
            return self._act(rgb)
        except Exception as e:      # pragma: no cover - red de seguridad
            self.errors = getattr(self, "errors", 0) + 1
            if self.errors <= 3:
                print(f"[agent] error en act() ({type(e).__name__}: {e}); sigo con la última acción", file=sys.stderr)
            self.calls += 1
            last = self.action if isinstance(self.action, dict) else {}
            return {"steer": float(last.get("steer", 0.0)), "acceleration": 1.0, "brake": False, "nitro": False,
                    "drift": False, "fire": False, "rescue": False}

    def _act(self, rgb):
        tick = self.calls * self.ticks_per_call
        if tick < self.go_tick:
            self.calls += 1
            self.action = start_action(tick, self.start_accel_tick)
            return self.action
        if self.first_drive_call is None:
            self.first_drive_call = self.calls
        if (self.calls - self.first_drive_call) % self.decide_every == 0:
            self.action = self._decide(rgb)
        else:
            self.action = {**drop_look_back(self.action), "rescue": False}
        self.calls += 1
        return self.action

    def _decide(self, rgb) -> dict:
        o = self.cfg.obs
        frame = resize_frames(rgb, o.height, o.width, self.device)
        if self.stack is None:
            self.stack = FrameStack(1, o.frame_stack, o.height, o.width, self.device)
            self.stack.reset(frame)
        else:
            self.stack.push(frame)
        with torch.no_grad():
            feat = self.model.encoder(self.stack.buf)
            mask = torch.ones(1, self.prev.shape[1] - 2, device=self.device)
            a = self.model.dist(feat, self.prev, mask).mode()[0].cpu().numpy()
            v_pred = float(self.model.aux(feat)[0, 0]) * 30.0
            stall = bool(self.model.stall(feat)[0, 0] > 0) if self.has_stall else False
            if self.specialists and self.track is None:
                self._detect_track(feat)
        self.stall_run = self.stall_run + 1 if stall else 0
        self.debug = {"v_pred": v_pred, "stall": stall}
        rescue = self._stuck(frame, float(a[1]), v_pred)
        self.prev = torch.tensor([[np.clip(a[0], -1, 1), np.clip(a[1], -1, 1), *(a[2:] > 0.5)]],
                                 dtype=torch.float32, device=self.device)
        self.decisions += 1
        return policy_to_env(a, self.cfg.env.brake_threshold, rescue, self.skid)

    def _detect_track(self, feat):
        """Media de la predicción de pista del modelo principal en las últimas `detect_decisions` decisiones;
        decide en cuanto una pista supera `detect_confidence`. Ventana deslizante: en una manga otro kart pegado
        delante tapa la vista unos segundos (la red ve entonces otra pista con mucha seguridad) y con una ventana
        fija de inicio la confianza no llegaba al umbral. Si en `detect_max_decisions` no se decide, conduce el
        principal."""
        p = torch.softmax(self.main_model.track(feat)[0, :len(self.track_names)], -1)
        if self.track_probs is None:
            self.track_probs = deque(maxlen=self.detect_steps)
        self.track_probs.append(p)
        if len(self.track_probs) < self.detect_steps:
            return
        probs = torch.stack(list(self.track_probs)).mean(0)
        i = int(probs.argmax())
        if float(probs[i]) >= self.detect_conf:
            self.track = self.track_names[i]
        elif self.decisions + 1 >= self.detect_max:
            self.track = "?"
        else:
            return
        if self.track in self.specialists:
            self.model, spec_stall = self.specialists[self.track]
            self.has_stall = self.use_stall and spec_stall
        print(f"[agent] pista detectada: {self.track} (p={float(probs[i]):.2f}); "
              f"modelo: {'especialista' if self.track in self.specialists else 'principal'}", file=sys.stderr)

    def _stuck(self, frame, lon: float, v_pred: float) -> bool:
        """Rescue heurístico: (a) velocidad media estimada por la red muy baja durante `slow_seconds`, o
        (b) frames casi iguales durante `stuck_seconds` mientras acelera."""
        self.recent.append((frame.float().mean(1), lon > 0.3))
        self.v_hist.append(v_pred)
        if self.cooldown > 0:
            self.cooldown -= 1
            return False
        if self.decisions < self.warmup_steps:
            return False
        slow = len(self.v_hist) == self.slow_steps and sum(self.v_hist) / len(self.v_hist) < self.slow_speed
        if slow or (self.has_stall and self.stall_run >= self.stall_steps):
            self.stall_run = 0
            self.recent.clear()
            self.v_hist.clear()
            self.cooldown = self.stuck_steps
            return True
        if len(self.recent) < self.stuck_steps:
            return False
        first = self.recent[0][0]
        still = max(float((f - first).abs().mean()) for f, _ in self.recent) < self.stuck_diff
        if still and all(acc for _, acc in self.recent):
            self.recent.clear()
            self.cooldown = self.stuck_steps
            return True
        return False

    def close(self):
        if self.device.type == "cuda":      # queda en el log del agente (límite del curso: 5 GB de VRAM)
            print(f"[agent] VRAM máxima: asignada {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, "
                  f"reservada {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", file=sys.stderr)
