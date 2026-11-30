"""Por pista, en los datos humanos de la caché: velocidad, fracción fuera de pista y coherencia
del flag is_on_road con la posición lateral. Sirve de referencia para drive_probe.py.

    python -m ppo_rl.analysis.human_track_stats
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from ..features import AUX_NAMES

I_V, I_LAT, I_ROAD = AUX_NAMES.index("v_fwd"), AUX_NAMES.index("lateral"), AUX_NAMES.index("on_road")


def main():
    root = Path("ppo_rl/cache/shards")
    acc = defaultdict(lambda: defaultdict(float))
    for d in sorted(root.iterdir()):
        meta = d / "meta.json"
        if not meta.exists():
            continue
        m = json.loads(meta.read_text())
        p = np.load(d / "priv.npy", mmap_mode="r")
        v, lat, road = p[:, I_V] * 30.0, np.abs(p[:, I_LAT]), p[:, I_ROAD] > 0.5
        a = acc[m["track"]]
        a["eps"] += 1
        a["steps"] += len(p)
        a["v"] += float(v.sum())
        a["off"] += float((~road).sum())
        a["off_inside"] += float((~road & (lat < 0.9)).sum())   # "fuera" pero dentro del ancho
        a["on_outside"] += float((road & (lat > 1.1)).sum())    # "dentro" pero fuera del ancho
        a["prog"] += m["terms"]["prog"]
        a["offterm"] += m["terms"]["off"]
    print(f"{'pista':24s} {'eps':>4s} {'h':>5s} {'v m/s':>6s} {'off%':>6s} {'off&|lat|<.9':>12s} "
          f"{'on&|lat|>1.1':>12s} {'prog/1k':>8s} {'off/1k':>8s}")
    out = {}
    for t, a in sorted(acc.items()):
        n = a["steps"]
        out[t] = dict(eps=int(a["eps"]), hours=n / 15 / 3600, v=a["v"] / n, off=a["off"] / n)
        print(f"{t:24s} {int(a['eps']):4d} {n / 15 / 3600:5.2f} {a['v'] / n:6.1f} {100 * a['off'] / n:6.1f} "
              f"{100 * a['off_inside'] / n:12.1f} {100 * a['on_outside'] / n:12.1f} "
              f"{1000 * a['prog'] / n:8.1f} {1000 * a['offterm'] / n:8.1f}")
    Path("ppo_rl/analysis/out/human_track_stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
