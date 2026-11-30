# Deep Prompting — agente de SuperTuxKart (Proyecto final, Deep Learning UTEC)

Agente que conduce en SuperTuxKart **solo con las imágenes del juego** (72×128 px, 4 frames apilados, 15 decisiones
por segundo). Red IMPALA-CNN de 1,88 M de parámetros entrenada con **DAgger** a partir de un conductor programado
(maestro con información privilegiada que solo se usa durante el entrenamiento). Corre en CPU (0 GB de VRAM).

## Entrega

`entrega/deep_prompting.zip` es la carpeta que se envía al profesor:

```
deep_prompting/
  agent.json          nombre, archivo de entrada, clase y pesos
  agent.py            clase Agent (solo usa act(rgb))
  tuxnet/             red, preprocesado y acciones
  weights/            3 redes de 7,5 MB: principal + especialista de lighthouse + especialista de 8 pistas difíciles
  requirements.txt    torch>=2.0, numpy, pyyaml
```

Al empezar la carrera la red principal reconoce la pista mirando la imagen y, si hay un especialista para ella,
le cede el control.

## Instalar (Windows o Linux, Python 3.11 de 64 bits)

```text
python -m venv .venv
.venv\Scripts\activate            (Linux: source .venv/bin/activate)
python install.py                 instala el motor (native/wheels) y el toolkit stk_agent
pip install torch tensorboard psutil
python -m stk_agent doctor --engine --config configs/test_collect.json
```

## Ver correr al agente

```text
python -c "import zipfile; zipfile.ZipFile('entrega/deep_prompting.zip').extractall('entrega')"
stk-agent play entrega/deep_prompting/agent.json --config configs/evaluation.json --out runs/prueba --show
```

Cambia `"track"` y `"difficulty"` en `configs/evaluation.json` para otra pista o dificultad (0 fácil, 1 media,
2 experto). `--show` abre la ventana del juego; el resultado queda en `runs/prueba/result.json`.

Varias carreras oficiales seguidas (puesto medio):

```text
python -m ppo_rl.official_eval entrega/deep_prompting/agent.json --tracks hacienda scotland --seeds 1 2 --out prueba
```

## Código del entrenamiento (`ppo_rl/`)

| Archivo | Qué hace |
|---|---|
| `teacher.py`, `teacher_params.json` | conductor programado (maestro) que usa el estado privilegiado del juego |
| `dagger.py`, `configs/dagger_*.yaml` | DAgger: el alumno conduce, el maestro etiqueta, se entrena con lo acumulado |
| `model.py`, `features.py`, `preprocess.py` | red IMPALA-CNN, acciones y preprocesado de imagen |
| `agent.py` | agente de despliegue (detección de pista + especialistas + rescate si se atasca) |
| `official_eval.py`, `analysis/heat_eval.py` | evaluación contra los bots y en mangas contra otros agentes |
| `make_entrega.py` | arma la carpeta de entrega desde checkpoints |
| `ENTRENAMIENTO.md`, `PLAN_MEJORA.md` | registro completo de experimentos y resultados |

Los checkpoints de entrenamiento y los datos (decenas de GB) no están en el repo; los pesos finales están dentro del
zip. Toolkit del curso: `src/stk_agent`, `configs/`; detalles del motor en `native/README.md`.
