"""Profesor con estado privilegiado (Learning by Cheating): conduce con la geometría de la pista.

No aprende nada: persecución pura (pure pursuit) de un punto de la ruta, velocidad objetivo por
curvatura con frenada anticipada, drift en curvas cerradas (mini-turbo), nitro en rectas y
disparo de ítems. Sirve para (1) etiquetar los estados que visita la red de píxeles (DAgger) y
(2) medir el techo de un conductor "perfecto" contra los bots.

La ruta se construye siguiendo el GRAFO de nodos de la pista (successors) desde el nodo en el
que está el kart, así que funciona en pistas con bifurcaciones y atajos. Es una función pura
del estado: puede etiquetar cualquier estado al que llegue el alumno.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np

from .features import SKID_COOLDOWN, find_kart, kart_frame


@dataclass
class TeacherParams:
    aim_base: float = 5.0         # m: distancia mínima del punto objetivo
    aim_per_v: float = 0.45       # s: + metros por cada m/s
    steer_gain: float = 1.3       # × ángulo de persecución pura / ángulo máx. de giro
    apex: float = 0.35            # fracción del semiancho útil hacia el interior de la curva
    apex_kappa: float = 0.03      # curvatura (1/m) a la que el desplazamiento al interior satura
    lat_acc: float = 30.0         # m/s²: v_curva = sqrt(lat_acc / curvatura)
    brake_dec: float = 14.0       # m/s²: deceleración con la que se planifica la frenada
    brake_margin: float = 2.5     # m/s por encima del objetivo antes de frenar (entre medias, soltar gas)
    horizon_s: float = 2.0        # s de pista por delante que se revisan para frenar
    drift_on: float = 0.85        # |giro deseado| que inicia el drift
    drift_off: float = 0.35       # |giro deseado| por debajo del cual lo suelta
    drift_min_v: float = 13.0     # m/s
    nitro_steer: float = 0.35     # usa nitro si |giro| < esto y no hay que frenar
    edge_gain: float = 0.6        # corrección extra cuando está cerca del borde / fuera
    width_margin: float = 1.5     # m que se dejan al borde al cortar por el interior
    skid_mode: float = 1.0        # 0: drift por |giro| (antiguo) · 1: derrape planificado por curva (mini-turbo)
    skid_window_s: float = 1.1    # s de curva sostenida por delante para iniciar el derrape (el turbo exige ≥ 1 s)
    skid_start_frac: float = 0.30 # curvatura media necesaria / curvatura máx. del kart para iniciarlo
    skid_min_frac: float = 0.08   # curvatura mínima (misma unidad) en toda la ventana: la curva no se interrumpe
    skid_hold_frac: float = 0.12  # por debajo de esto en los próximos 0,35 s, suelta (cobra el turbo en la recta)
    collect_reach: float = 0.0    # m: desvío lateral máximo para ir a por nitro/cajas (0 = no recoger)
    collect_range: float = 22.0   # m por delante en los que se buscan ítems
    avoid_margin: float = 0.0     # m: si un plátano/chicle queda a menos de esto de la trazada, se esquiva (0 = no)
    avoid_kart: float = 0.0       # m: esquivar karts MÁS LENTOS (parados, accidentados) que queden a menos de esto de la trazada (0 = no)
    avoid_kart_dv: float = 5.0    # m/s de diferencia de velocidad a partir de la cual un kart de delante es un obstáculo
    defend_mode: float = 0.0      # 1: con chicle, levantar el escudo si el de atrás (< 30 m) lleva tarta/bolo/desatascador
    # 0: disparar en cuanto se tiene · 1: reglas de la IA, solo adelante · 2: + hacia atrás (look_back) apuntando
    # con el estado · 3: hacia atrás "a ciegas" (sin usar quién viene detrás: lo que puede imitar la red de píxeles)
    items_mode: float = 2.0

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None, track: str | None = None):
        """`d` puede traer ajustes por pista en d["_tracks"][nombre] (el profesor es privilegiado:
        sabe en qué pista está). Se aplican encima de los valores generales."""
        names = {f.name for f in fields(cls)}
        d = dict(d or {})
        if track:
            d.update((d.get("_tracks") or {}).get(track, {}))
        return cls(**{k: float(v) for k, v in d.items() if k in names})


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class TrackGraph:
    """Segmentos de la pista (nodo i: de start_i a end_i) y sus sucesores."""

    def __init__(self, track: dict):
        nodes = np.asarray(track["path_nodes"], np.float64)
        self.start, self.end = nodes[:, 0, [0, 2]], nodes[:, 1, [0, 2]]
        self.width = np.asarray(track["path_width"], np.float64).reshape(-1)
        self.n = len(nodes)
        off = track.get("successor_offsets")
        val = track.get("successor_values")
        if off is not None and len(off) == self.n + 1:
            off, val = np.asarray(off), np.asarray(val)
            self.succ = [int(val[off[i]]) if off[i + 1] > off[i] else (i + 1) % self.n for i in range(self.n)]
        else:   # sin grafo: el siguiente por distancia
            dist = np.asarray(track["path_distance"], np.float64)
            order = list(np.argsort(dist[:, 0], kind="stable"))
            self.succ = [0] * self.n
            for a, b in zip(order, order[1:] + order[:1]):
                self.succ[a] = int(b)

    def nearest(self, loc, hint: int) -> tuple[int, float]:
        """Segmento más cercano a `loc` entre hint y sus vecinos en la cadena; devuelve (nodo, t)."""
        best, best_t, best_d = hint, 0.0, 1e18
        cand, j = [], hint
        for _ in range(4):              # hint y 3 sucesores
            cand.append(j)
            j = self.succ[j]
        for i in cand:
            a, b = self.start[i], self.end[i]
            ab = b - a
            t = float(np.clip((loc - a) @ ab / max(ab @ ab, 1e-9), 0.0, 1.0))
            dd = float(np.sum((a + t * ab - loc) ** 2))
            if dd < best_d:
                best, best_t, best_d = i, t, dd
        return best, best_t

    def ahead(self, node: int, t: float, dist_m: float, step: float = 1.0):
        """Polilínea muestreada cada `step` m desde (node, t) siguiendo sucesores."""
        pts, wid = [], []
        a, b = self.start[node], self.end[node]
        cur = a + t * (b - a)
        pts.append(cur)
        wid.append(self.width[node])
        need = dist_m
        i = node
        left_in_seg = float(np.hypot(*(b - cur)))
        carry = 0.0
        guard = 0
        while need > 0 and guard < 400:
            guard += 1
            seg_dir = self.end[i] - self.start[i]
            seg_len = float(np.hypot(*seg_dir))
            u = seg_dir / seg_len if seg_len > 1e-6 else np.array([0.0, 1.0])
            pos = cur
            d = step - carry
            while d <= left_in_seg and need > 0:
                p = pos + u * d
                pts.append(p)
                wid.append(self.width[i])
                need -= step
                d += step
            carry = left_in_seg - (d - step)
            i = self.succ[i]
            cur = self.start[i]
            # hueco entre el final de un segmento y el inicio del siguiente: se salta
            left_in_seg = float(np.hypot(*(self.end[i] - self.start[i])))
        return np.asarray(pts), np.asarray(wid)


# Radio de giro mínimo del kart mediano (tux) según la velocidad (kart_characteristics.xml)
_TURN_V = (0.0, 10.0, 25.0, 45.0)
_TURN_R = (2.3, 8.625, 17.25, 34.5)

# Powerup.Type y Attachment.Type del motor
GUM, CAKE, BOWLING, ZIPPER, PLUNGER, SWITCH, SWATTER, RUBBERBALL, PARACHUTE, ANVIL = range(1, 11)
ATT_PARACHUTE, ATT_ANVIL, ATT_BOMB, ATT_SWATTER, ATT_SHIELD = 0, 1, 2, 3, 6


def use_item(state: dict, k: dict, loc, fwd, right, straight: bool, mode: float,
             defend: float = 0.0) -> tuple[bool, bool]:
    """(fire, look_back) para el ítem que lleva el kart. Reglas de la IA Expert del juego
    (SkiddingAI::handleItems, item_skill 5) con lo que expone el estado: rival más cercano por
    delante y por detrás (distancia sobre la pista y ángulo en el marco del kart)."""
    pu = k.get("powerup") or {}
    typ = int(pu.get("type") or 0)
    if typ == 0 or int(pu.get("num") or 0) <= 0:
        return False, False
    if mode < 0.5:
        return True, False
    me = float(k["overall_distance"])
    ahead = behind = None
    d_ahead = d_behind = 1e9
    for r in state["karts"]:
        if r["id"] == k["id"] or r.get("has_finished_race"):
            continue
        d = float(r["overall_distance"]) - me
        if 0 <= d < d_ahead:
            ahead, d_ahead = r, d
        elif d < 0 and -d < d_behind:
            behind, d_behind = r, -d

    def angle(r):
        rel = np.asarray(r["location"], np.float64)[[0, 2]] - loc
        return float(np.arctan2(abs(rel @ right), abs(rel @ fwd)))

    def slower(r):
        return float(r.get("speed") or 0.0) < float(k.get("speed") or 0.0)

    def att(r):
        return int((r.get("attachment") or {}).get("type", 9))

    ang_a = angle(ahead) if ahead is not None else 9.0
    ang_b = angle(behind) if behind is not None else 9.0
    my_att = att(k)
    shielded = float(k.get("shield_time") or 0.0) > 2.0
    can_back = mode > 1.5
    fire = back = False
    if mode > 2.5:
        # A ciegas: si hay blanco delante (visible en la imagen) se dispara delante con las reglas de la IA; si
        # no, el ítem se suelta/lanza hacia atrás enseguida, salvo que vayamos últimos (nadie detrás).
        n_k = len(state["karts"])
        last = int(k.get("position") or 1) >= n_k
        if typ == GUM:
            if my_att in (ATT_PARACHUTE, ATT_ANVIL) or (my_att == ATT_BOMB and float(k["attachment"]["time_left"]) < 2.0):
                return True, False
            return (not last), (not last)
        if typ == BOWLING and not shielded:
            if ahead is not None and ang_a < 0.2 and att(ahead) != ATT_SHIELD and d_ahead < 10.0:
                return True, False
            return (not last), (not last)
        if typ == CAKE and not shielded:
            if ahead is not None and d_ahead < 20.0 and ang_a < 0.5 and att(ahead) != ATT_SHIELD:
                return True, False
            return (not last), (not last)
        if typ == PLUNGER and not shielded:
            if ahead is not None and d_ahead < 30.0:
                return True, False
            return (not last), (not last)
    if typ == GUM:
        threat = (defend > 0.5 and behind is not None and d_behind < 30.0
                  and int((behind.get("powerup") or {}).get("type") or 0) in (CAKE, BOWLING, PLUNGER))
        if threat and float(k.get("shield_time") or 0.0) <= 0.0:
            return True, False                            # escudo antes de que dispare
        if my_att in (ATT_PARACHUTE, ATT_ANVIL) or (my_att == ATT_BOMB and float(k["attachment"]["time_left"]) < 2.0):
            fire = True                                   # el escudo quita el accesorio malo
        elif can_back and d_behind < 8.0 and ang_b < 0.2:
            fire = back = True                            # chicle al suelo delante del perseguidor
        elif not can_back and d_behind < 15.0:
            fire = True                                   # escudo
    elif typ == CAKE and not shielded:
        f_a = (30.0 - d_ahead) if (d_ahead < 20.0 and ang_a < 0.5) else -100.0
        f_b = (25.0 - d_behind) if (d_behind < 25.0 and ang_b < 0.5) else -100.0
        if ahead is not None:
            f_a += -50.0 if slower(ahead) else 25.0
            if att(ahead) == ATT_SWATTER:
                f_a += 75.0 if slower(ahead) else 15.0
            if att(ahead) == ATT_SHIELD and ang_a < 0.2:
                f_a -= 100.0
        if behind is not None:
            f_b += -50.0 if slower(behind) else 25.0
            if att(behind) == ATT_SWATTER and not slower(behind):
                f_b += 25.0
        if not can_back:
            f_b = -1e9
        back = f_b > f_a
        fire = (f_b if back else f_a) > 0
    elif typ == BOWLING and not shielded:
        s_a = ahead is not None and ang_a < 0.2 and att(ahead) != ATT_SHIELD
        s_b = can_back and behind is not None and ang_b < 0.2
        if s_a or s_b:
            back = (s_b and not s_a) or (s_b and d_behind < d_ahead)
            fire = (d_behind < 30.0) if back else (d_ahead < 10.0)
    elif typ == PLUNGER and not shielded:
        back = can_back and ((behind is not None and ahead is not None and d_behind < d_ahead) or ahead is None)
        fire = (d_behind if back else d_ahead) < 30.0
    elif typ == SWATTER:
        near = min(d_ahead, d_behind) < 4.0
        fire = near or my_att in (ATT_PARACHUTE, ATT_ANVIL, ATT_BOMB)
    elif typ == RUBBERBALL:
        fire = ahead is not None and not shielded
    elif typ == ZIPPER:
        fire = straight and not bool(k.get("jumping"))
    else:                       # SWITCH, PARACHUTE, ANVIL: no dependen de la puntería
        fire = True
    return bool(fire), bool(fire and back)


class Teacher:
    def __init__(self, track: dict, params: TeacherParams | dict | None = None, name: str | None = None):
        self.g = TrackGraph(track)
        self.p = TeacherParams.from_dict(params, name) if isinstance(params, dict) or params is None else params
        self._skf = 1.0          # skeed_factor del paso anterior: si sube (o está al máximo) el kart está derrapando
        self._skid_steps = 0     # decisiones seguidas derrapando (el turbo exige ≥ 1 s)
        self._cool = 0           # decisiones que faltan para poder iniciar otro derrape (como SkidTracker)
        self.ctx: dict = {}      # magnitudes internas del último act(): las usa el experto residual (expert.py)

    def _item_target(self, state, k, loc, pts, wid, head, ia, shift, target, p):
        """Desvía el punto objetivo hacia nitro/cajas alcanzables y lejos de plátanos/chicles.
        Tipos de Item del motor: 0 caja, 1 plátano, 2 nitro grande, 3 nitro pequeño, 4 chicle."""
        n = int(min(p.collect_range, len(pts) - 1))
        if n < 6:
            return target
        seg = pts[:n + 1]
        nrm = np.stack([np.cos(head[:n + 1]), -np.sin(head[:n + 1])], 1)      # derecha de la pista en cada punto
        lat0 = float((loc - pts[0]) @ nrm[0])
        has_pu = int((k.get("powerup") or {}).get("type") or 0) != 0
        energy = float(k.get("energy") or 0.0)
        best, avoid = None, None
        obst = []            # (j, lateral) de todos los plátanos/chicles cercanos, para no esquivar uno hacia otro
        for it in state.get("items", []):
            typ = int(it.get("type") or 0)
            pos = np.asarray(it["location"], np.float64)[[0, 2]]
            d2 = np.sum((seg - pos) ** 2, 1)
            j = int(np.argmin(d2))
            if j < 3 or j >= n or d2[j] > 400.0:
                continue
            lat = float((pos - seg[j]) @ nrm[j])
            line = lat0 + (shift - lat0) * min(j / max(ia, 1), 1.0)       # dónde pasaría la trazada actual
            dev = lat - line
            if typ in (1, 4):
                if j <= 24:
                    obst.append((j, lat))
                if p.avoid_margin > 0 and abs(dev) < p.avoid_margin and j <= 18 and (avoid is None or j < avoid[0]):
                    avoid = (j, lat, dev)
            elif p.collect_reach > 0 and abs(dev) < p.collect_reach and abs(lat) < wid[j] / 2 - 0.5:
                if (typ == 0 and has_pu) or (typ in (2, 3) and energy >= 19.0) or typ not in (0, 2, 3):
                    continue
                score = j + (0.0 if typ == 2 else 4.0 if typ == 0 else 8.0)      # cerca primero; nitro grande > caja > pequeño
                if best is None or score < best[0]:
                    best = (score, pos)
        if p.avoid_kart > 0:
            my_v = float(k.get("speed") or 0.0)
            for r in state["karts"]:
                if r["id"] == k["id"] or my_v - float(r.get("speed") or 0.0) < p.avoid_kart_dv:
                    continue
                pos = np.asarray(r["location"], np.float64)[[0, 2]]
                d2 = np.sum((seg - pos) ** 2, 1)
                j = int(np.argmin(d2))
                if j < 3 or j > 20 or d2[j] > 100.0:
                    continue
                lat = float((pos - seg[j]) @ nrm[j])
                dev = lat - (lat0 + (shift - lat0) * min(j / max(ia, 1), 1.0))
                if abs(dev) < p.avoid_kart and (avoid is None or j < avoid[0]):
                    avoid = (j, lat, dev, p.avoid_kart)
        if avoid is not None:
            j, lat, dev = avoid[:3]
            margin = avoid[3] if len(avoid) > 3 else p.avoid_margin
            jj = int(min(max(j, 6), len(pts) - 1))
            if len(avoid) == 3 and len(obst) > 1:
                # varios obstáculos juntos: pasar por el hueco libre más cercano a la trazada
                group = [o for o in obst if abs(o[0] - j) <= 5]
                line = lat - dev
                half = wid[j] / 2 - 0.8
                cands = [o[1] + sgn * (margin + 0.8) for o in group for sgn in (-1.0, 1.0)]
                cands = [c for c in cands if abs(c) <= half and all(abs(c - o[1]) >= margin + 0.5 for o in group)]
                if cands:
                    c = min(cands, key=lambda x: abs(x - line))
                    return seg[min(jj, n)] + c * nrm[min(jj, n)]
            side = 1.0 if dev < 0 else -1.0                      # apartarse por el lado en que ya está la trazada
            if abs(lat + side * (margin + 0.8)) > wid[j] / 2 - 0.8:
                side = -side                                    # sin sitio por ese lado
            return seg[min(jj, n)] + (lat + side * (margin + 0.8)) * nrm[min(jj, n)]
        if best is not None:
            return best[1]
        return target

    def act(self, state: dict, slot: int) -> np.ndarray:
        """Acción en espacio de política: [steer, lon, drift, fire, nitro, look_back]."""
        p, g = self.p, self.g
        k = find_kart(state, slot)
        loc, fwd, right = kart_frame(k)
        vel = np.asarray(k["velocity"], np.float64)[[0, 2]]
        v = float(vel @ fwd)
        hint = int(k.get("node") or 0) % g.n
        node, t = g.nearest(loc, hint)
        hor = float(np.clip(p.horizon_s * max(v, 8.0), 20.0, 120.0))
        aim = float(np.clip(p.aim_base + p.aim_per_v * max(v, 0.0), 4.0, 60.0))
        pts, wid = g.ahead(node, t, max(hor, aim) + 14.0)
        m = len(pts)
        # rumbo y curvatura a lo largo de la polilínea
        dvec = np.diff(pts, axis=0)
        head = np.arctan2(dvec[:, 0], dvec[:, 1]) if m > 1 else np.zeros(1)
        head = np.concatenate([head, head[-1:]])
        span = 5
        kap = np.zeros(m)
        if m > 2 * span + 1:
            kap[span:-span] = _wrap(head[2 * span:] - head[:-2 * span]) / (2 * span)
            kap[:span], kap[-span:] = kap[span], kap[-span - 1]

        # --- punto objetivo, desplazado al interior de la curva
        ia = int(min(round(aim), m - 1))
        kap_a = float(np.mean(kap[max(ia - 3, 0): ia + 4]))
        half = max(wid[ia] / 2 - p.width_margin, 0.0)
        shift = p.apex * half * float(np.clip(kap_a / p.apex_kappa, -1, 1))
        tdir = np.array([np.sin(head[ia]), np.cos(head[ia])])
        tright = np.array([tdir[1], -tdir[0]])
        target = pts[ia] + shift * tright
        if ((p.collect_reach > 0 or p.avoid_margin > 0) and state.get("items")) or (p.avoid_kart > 0 and len(state["karts"]) > 1):
            target = self._item_target(state, k, loc, pts, wid, head, ia, shift, target, p)
        rel = target - loc
        x, z = float(rel @ right), float(rel @ fwd)

        # --- persecución pura
        wb = float(k.get("wheel_base") or 1.2)
        max_steer = float(k.get("max_steer_angle") or 0.4)
        delta = np.arctan2(2.0 * wb * x, max(x * x + z * z, 1e-3))
        steer_raw = p.steer_gain * delta / max(max_steer, 0.05)
        d0 = np.array([np.sin(head[0]), np.cos(head[0])])
        lat_now = float((loc - pts[0]) @ np.array([d0[1], -d0[0]])) / max(wid[0] / 2, 1.0)
        if abs(lat_now) > 0.8:
            steer_raw -= p.edge_gain * (abs(lat_now) - 0.8) * np.sign(lat_now)
        if z < 0:
            steer_raw = np.sign(x) if x != 0 else 1.0
        steer = float(np.clip(steer_raw, -1, 1))

        # --- velocidad permitida en el horizonte, con frenada planificada
        hi = int(min(hor, m - 1))
        s = np.arange(0, hi + 1, 2)
        v_curve = np.sqrt(p.lat_acc / np.maximum(np.abs(kap[s]), 1e-4))
        v_allow = float(np.min(np.sqrt(v_curve ** 2 + 2 * p.brake_dec * s)))
        if v > v_allow + p.brake_margin:
            lon = -1.0
        elif v > v_allow:
            lon = 0.0
        else:
            lon = 1.0

        on_ground = not bool(k.get("jumping"))
        skf = float(k.get("skeed_factor") or 1.0)
        skidding_now = skf > 1.0 and (skf > self._skf + 1e-4 or skf >= 2.49)
        if not skidding_now:
            self._cool = SKID_COOLDOWN if self._skid_steps > 0 else max(self._cool - 1, 0)
        self._skid_steps = self._skid_steps + 1 if skidding_now else 0
        steer_frac = steer        # giro deseado como fracción del máximo, antes del mapa de derrape
        kmax = 1.0 / float(np.interp(max(v, 0.0), _TURN_V, _TURN_R))
        if p.skid_mode < 0.5:
            # --- drift con histéresis sobre el derrape real del kart (versión antigua)
            want = abs(steer_raw)
            drift = on_ground and v > p.drift_min_v and (want > p.drift_on or (skf > 1.0 and want > p.drift_off))
        else:
            # --- derrape planificado: el motor da +4,5 m/s 3 s al soltar un derrape de ≥ 1 s (+6,5 si ≥ 3 s).
            # Derrapando, el giro real queda en ±[0,2, 0,8] del máximo hacia el lado del derrape
            # (Skidding::updateSteering); se invierte ese mapa para seguir la misma trayectoria.
            if skidding_now:
                yaw = float(np.asarray(k.get("angular_velocity", [0, 0, 0]))[1])
                sdir = 1.0 if yaw >= 0 else -1.0
                w = int(np.clip(v * 0.35, 4, m - 1))
                drift = (on_ground and v > 10.5 and lon >= 0
                         and float(np.mean(kap[1:w + 1])) * sdir / kmax > p.skid_hold_frac)
                if drift:
                    steer = float(sdir * np.clip((sdir * steer - 0.5) / 0.3, -1, 1))
                    if steer == 0.0:
                        steer = 1e-3 * sdir
            else:
                w = int(np.clip(v * p.skid_window_s, 8, m - 1))
                seg = kap[1:w + 1]
                sdir = 1.0 if float(np.mean(seg)) >= 0 else -1.0
                frac = seg * sdir / kmax
                drift = (on_ground and v > p.drift_min_v and lon > 0 and abs(lat_now) < 0.9
                         and float(frac.mean()) > p.skid_start_frac and float(frac.min()) > p.skid_min_frac
                         and steer * sdir > 0.05 and self._cool == 0)
        self._skf = skf

        # --- nitro e ítems
        energy = float(k.get("energy") or 0.0)
        nitro = energy > 0.01 and abs(steer) < p.nitro_steer and lon > 0 and v > 5.0 and abs(lat_now) < 1.0
        straight = abs(steer) < 0.2 and lon > 0 and abs(lat_now) < 0.9
        fire, back = use_item(state, k, loc, fwd, right, straight, p.items_mode, p.defend_mode)
        self.ctx = dict(k=k, loc=loc, fwd=fwd, right=right, vel=vel, v=v, pts=pts, wid=wid, head=head, kap=kap,
                        lat_now=lat_now, v_allow=v_allow, kmax=kmax, skidding=skidding_now,
                        skid_steps=self._skid_steps, skf=skf, energy=energy, steer_frac=steer_frac)
        return np.array([steer, lon, float(drift), float(fire), float(nitro), float(back)], np.float32)
