"""Empaqueta el agente en una carpeta AUTOCONTENIDA para entregar (no depende de este repo).

    python -m ppo_rl.make_entrega --policy runs/ppo_rl/dagger2/policy_0940.pt --out entrega --name grupo_tux

Resultado:
    entrega/agent.json          manifiesto del toolkit (name, entry, class, config)
    entrega/agent.py            clase Agent (act(rgb) → Action)
    entrega/tuxnet/             copia mínima del código de la red (config, features, model, preprocess)
    entrega/weights/policy.pt   pesos + configuración con la que se entrenó
    entrega/LEEME.txt           cómo probarla

Requisitos en la máquina que evalúa: el toolkit `stk_agent` (con su motor) y PyTorch. Usa GPU si hay
(config.device = "cuda") y cae a CPU si no.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = ("config.py", "features.py", "model.py", "preprocess.py")
PKG = "tuxnet"

LEEME = """Agente de SuperTuxKart (solo imágenes) — carpeta autocontenida.

Probar contra los bots (desde la carpeta del toolkit, donde está configs/evaluation.json):
    python -m stk_agent play {out}/agent.json --config configs/evaluation.json --out resultados_prueba

Enfrentar con otros agentes:
    python -m stk_agent race {out}/agent.json otro/agent.json --config configs/evaluation.json --out carrera

Requisitos: stk_agent 0.6.8 (motor 0.7.4+lookback.1) y PyTorch >= 2.0. Con GPU usa ~0,3 GB de VRAM;
sin GPU funciona en CPU (más lento). Para forzar CPU: "device": "cpu" en agent.json.

Pesos: weights/policy.pt ({steps}). Generado con ppo_rl/make_entrega.py desde {policy}.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", default="entrega")
    ap.add_argument("--name", default="tux_dagger")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="sobrescribir la carpeta si existe")
    ap.add_argument("--specialist", action="append", default=[], metavar="PISTA=policy.pt",
                    help="modelo especialista para una pista (el principal debe traer la cabeza `track`)")
    ap.add_argument("--use-stall", action="store_true", help="usar la cabeza de atasco de la red para pedir rescate")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} ya existe (usa --force)")
        shutil.rmtree(out)
    (out / PKG).mkdir(parents=True)
    (out / "weights").mkdir()
    for m in MODULES:
        shutil.copy2(HERE / m, out / PKG / m)
    (out / PKG / "__init__.py").write_text('"""Red y preprocesado del agente (copia mínima de ppo_rl)."""\n', encoding="utf-8")
    shutil.copy2(args.policy, out / "weights" / "policy.pt")

    src = (HERE / "agent.py").read_text(encoding="utf-8")
    start = src.index("sys.path.insert(0, str(Path(__file__).resolve().parent.parent))")
    end = src.index("class Agent:")
    header = (
        "sys.path.insert(0, str(Path(__file__).resolve().parent))  # para importar tuxnet (va junto a este archivo)\n\n"
        "from stk_agent import Action  # noqa: E402\n"
        f"from {PKG}.config import config_from_dict  # noqa: E402\n"
        f"from {PKG}.features import ACTION_DIM, SkidTracker, drop_look_back, policy_to_env  # noqa: E402\n"
        f"from {PKG}.model import ActorCritic, load_state_compat  # noqa: E402\n"
        f"from {PKG}.preprocess import FrameStack, resize_frames  # noqa: E402\n\n"
        "NEUTRAL = {\"steer\": 0.0, \"acceleration\": 0.0, \"brake\": False, \"nitro\": False,\n"
        "           \"drift\": False, \"fire\": False, \"rescue\": False}\n\n\n"
        "def start_action(tick: int, start_accel_tick: int) -> dict:\n"
        "    \"\"\"Acción durante la cuenta atrás: neutra, o gas a fondo desde start_accel_tick.\"\"\"\n"
        "    if start_accel_tick >= 0 and tick >= start_accel_tick:\n"
        "        return {**NEUTRAL, \"acceleration\": 1.0}\n"
        "    return NEUTRAL\n\n\n")
    (out / "agent.py").write_text(src[:start] + header + src[end:], encoding="utf-8")

    base = json.loads((HERE / "agent_dagger.json").read_text(encoding="utf-8"))
    cfg = dict(base["config"])
    cfg.update(checkpoint="weights/policy.pt", device=args.device)
    if args.use_stall:
        cfg["use_stall"] = True
    copied = {}      # mismo modelo para varias pistas (PISTA1,PISTA2=pt o repetido): una sola copia
    for item in args.specialist:
        tracks, _, src = item.partition("=")
        tracks = [t for t in tracks.split(",") if t]
        key = str(Path(src).resolve())
        if key not in copied:
            copied[key] = f"policy_{tracks[0]}.pt" if len(tracks) == 1 else f"policy_especialista{len(copied) + 1}.pt"
            shutil.copy2(src, out / "weights" / copied[key])
        for track in tracks:
            cfg.setdefault("specialists", {})[track] = copied[key]
    manifest = {"name": args.name, "entry": "agent.py", "class": "Agent", "config": cfg}
    (out / "agent.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    steps = ""
    try:
        import torch
        ck = torch.load(args.policy, map_location="cpu", weights_only=False)
        steps = f"{sum(v.numel() for v in ck['model'].values()):,} parámetros"
    except Exception:
        pass
    (out / "LEEME.txt").write_text(LEEME.format(out=out.name, steps=steps, policy=args.policy), encoding="utf-8")
    print(f"[entrega] {out.resolve()}  ({sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
