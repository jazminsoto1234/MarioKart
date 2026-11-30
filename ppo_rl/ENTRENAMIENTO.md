# Entrenamiento: qué se decidió y por qué (14-11-2026)

## Cómo correrlo

```powershell
pwsh -ExecutionPolicy Bypass -File ppo_rl\run_night.ps1
# opcional: -Until 07:30  (hora a la que PPO guarda y para; después corre la evaluación oficial)
```

Hace, en orden y de forma reanudable:
1. caché (si falta);
2. preentrenamiento BC;
3. una carrera oficial del BC;
4. PPO hasta `-Until`;
5. 3 carreras oficiales del PPO.

Para seguir entrenando, vuelve a correr el mismo comando la noche siguiente: el PPO continúa desde `runs/ppo_rl/main/last.pt`.

| Qué mirar | Dónde |
|---|---|
| Log de la noche | `runs/night_logs/night_*.log` |
| Curvas | `.venv\Scripts\tensorboard --logdir runs/ppo_rl` → http://localhost:6006 (`ep/finished`, `ep/rank`, `win/race3`, `terms/*`) |
| Resultado oficial | `runs/official_eval/*/summary.json` (puesto medio, % victorias, % podio) |
| Modelo para entregar | `ppo_rl/agent.json` → `runs/ppo_rl/main/policy.pt` |
| Probarlo a mano | `.venv\Scripts\python -m stk_agent play ppo_rl/agent.json --config configs/evaluation.json --out runs/play_01 --show` |
| Evaluación más amplia | `.venv\Scripts\python -m ppo_rl.official_eval ppo_rl/agent.json --tracks lighthouse abyss scotland --seeds 1 2 --slots 0 3 --out runs/official_eval/X` |

## Mapa de discos

| Qué | Dónde | Tamaño | ¿Se puede borrar? |
|---|---|---|---|
| Drive completo (858 episodios, 24 grupos) | `E:\MarioKart_drive\data` (enlazado como `data/drive`) | 116 GB, de los que ~90 GB son `rgb.mp4` | Los `rgb.mp4`, sí, **en cuanto la caché esté hecha** (ver abajo). Los `data.h5` (25 GB) conviene guardarlos. |
| Caché de entrenamiento (frames 72×128 a 15 Hz + estado + recompensa) | `ppo_rl/cache/shards` (C:) | ~50 GB | Al terminar el proyecto. |
| Checkpoints, métricas y logs | `runs/` (C:) | < 2 GB | Conserva `runs/ppo_rl/main/policy.pt`. |
| Script de descarga (reanudable) y token de rclone (solo lectura) | `E:\MarioKart_drive\download.ps1`, config de rclone | — | El acceso se revoca en myaccount.google.com → Seguridad → Apps de terceros. |

Para liberar ~90 GB cuando ya no necesites rehacer la caché, haz el borrado **tú**:

```powershell
Get-ChildItem E:\MarioKart_drive\data -Recurse -Filter rgb.mp4 | Remove-Item
```

## Lo que dicen los datos

El análisis está en `ppo_rl/analysis/analyze_demos.py` y sus salidas en `ppo_rl/analysis/out/*.csv`.

- **Volumen:** 841 episodios humanos, 36,7 h, 47 conductores, todos a teclado.
- **Formato:** el 86 % en dificultad 2, el 97 % con 8 karts y el 95 % a 3 vueltas.
- **Pistas:** lighthouse tiene 7,2 h; el resto entre 0,4 y 3,4 h cada una, y las 21 pistas están cubiertas. Hay muy poca reversa (17 episodios).

### Quién gana y cómo

Son 621 carreras terminadas en formato de competencia: 8 karts, Expert, 3 vueltas. Los humanos ganan el 30 %, pero el resultado es bimodal: o ganan o quedan 8º (198 casos).

| Predictor (Spearman con el puesto final; negativo = ayuda) | ρ |
|---|---|
| Velocidad media | **−0,62** |
| Uso de nitro | **−0,47** |
| Uso de drift (mini-turbo) | **−0,38** |
| Fracción fuera de pista | +0,36 |
| Golpes recibidos / min | +0,32 |
| Disparos / min | +0,17 (disparar más **no** ayuda: los últimos reciben más ítems) |
| Puesto de salida | −0,05 (irrelevante) |

Ganadores (1º) frente a perdedores (4º–8º):

| | Ganadores | Perdedores |
|---|---|---|
| Velocidad media | 23,2 m/s | 20,8 m/s |
| Drift | 11,5 % del tiempo | 3,9 % |
| Nitro | 5,9 % | 1,9 % |
| Fuera de pista | 6,7 % | 12,6 % |
| Golpes por minuto | 1,3 | 2,4 |

**Conclusión:** se gana por ritmo puro: ir rápido, hacer drift, usar el nitro y no salirse. Los ítems son de segundo orden. Por eso la recompensa sigue dominada por el progreso, y el nitro quedó siempre habilitado (antes estaba bloqueado en contrarreloj).

### ¿Ir primero te castiga?

**No, en neto conviene ir primero.**
- El líder recibe más parachutes y swatters (los ítems de los de atrás apuntan hacia adelante) y casi no le salen zippers: el último saca un 44 % de zippers y el primero un 8 %.
- Pero recibe **menos golpes en total**: 0,8 por minuto, frente a 2,3 del último, porque adelante no hay tráfico.
- El que va 1º a mitad de carrera gana el 58 % de las veces; a 3/4 de carrera, el 75 %.
- Los humanos ganadores remontan: van, de media, 3,7º al 25 % de la carrera, 2,5º al 50 % y 1,5º al 75 %.

### Karts

Con bots, el kart importa algo:

| Karts | Puesto medio |
|---|---|
| beastie, amanda, pidgin, puffy | ~3,8–4,1 |
| kiki, sara_the_racer, wilber | ~5,0–5,3 |

El config oficial fija `tux`, que queda en el medio, así que se entrena con kart aleatorio.

## La salida (medido en el motor, `ppo_rl/analysis/start_probe.py`)

- La cuenta atrás dura **301 ticks**: intro 3 s, READY 1 s y SET 1 s. El agente recibe frames desde el tick 0.
- Hay un **turbo de salida**: acelerar al empezar SET da **+7 % de distancia** a los 4 s del GO. Se midió con 8 karts, 6 semillas y 4 puestos de salida, en lighthouse y en black_forest. El mejor tick es el **246**.
- `agent.py` y el entorno de entrenamiento usan la misma salida programada: neutro, gas desde el tick 246 y la red toma el control en el GO. Así la red nunca ve frames de cuenta atrás que no vio al entrenar.

## Decisiones de entrenamiento y su fuente

| Decisión | Por qué |
|---|---|
| **20 pistas**, sin pistas reservadas, con lighthouse al 20 % | pystk2 solo trae 21. Para el profesor, una pista "no vista" solo puede ser una de ellas **en reversa** o con otro kart, y eso se cubre aleatorizando ambas cosas. lighthouse es la pista del config oficial. **`mines` se excluye** porque hace caer el simulador de Windows al cargarla, incluso sola (`ppo_rl/analysis/reset_probe.py`). Las otras 20 aguantaron 120 reinicios seguidos. Los 4 episodios humanos en mines sí entran al BC, porque no necesitan el motor. |
| BC con advantage weighting (AWR, β = 1) sobre 699 episodios, validando con 3 grupos completos | Hay 47 conductores de nivel desigual: los errores entrenan al crítico y las buenas jugadas, al actor. |
| Objetivos auxiliares: **la línea central a 5, 10, 20, 30, 45, 60 y 80 m**, rumbo, velocidad, puesto | Es el "aim point" del homework de pystk de UT Austin y la idea de *Learning by Cheating*: que la red aprenda dónde va la pista. Es lo que mejor transfiere entre pistas. |
| Aumentación RAD (desplazamiento ±4 px, brillo/contraste ±15 %) en el BC | RAD y DrAC: el crop/shift es la aumentación que más ayuda a generalizar. No se usa flip, porque invertiría el HUD y el steer. |
| Recompensa al estilo GT Sophy / Fuchs: progreso sobre la línea central, pared y fuera de pista ∝ v², adelantamiento de suma cero, bonus por puesto al final (20) | Diseños con resultados publicados. La penalización por choque ya no se dispara en saltos ni con parachute, anvil o bomb. |
| PPO con crítico asimétrico V(h, s) y KL decreciente hacia el BC | El crítico ve el estado privilegiado; el actor, solo píxeles. El KL evita olvidar lo imitado al principio. |
| Escenarios: 25 % contrarreloj, 50 % carrera de competencia, 25 % carreras cortas variadas | La contrarreloj cubre la conducción en las 21 pistas, con 30 % de reversa. La carrera de competencia es 8 karts, Expert, 3 vueltas e ítems. Las cortas dan más señal de puesto final. |
| 4 simuladores a 640×360 | En el benchmark, 4 y 6 dan lo mismo (~194 decisiones/s). 320×180 solo gana un 18 % y cambia la imagen respecto de la evaluación. |

## Correcciones al código original

1. **Escala del crítico.** PPO normalizaba las recompensas, pero el crítico se había preentrenado sin normalizar, y el normalizador traído del BC casi no se adaptaba. Ahora `norm_reward: false` y el `count` de ese normalizador se recorta al arrancar.
2. **Penalización por choque.** Excluye saltos y los attachments que frenan (parachute, anvil, bomb).
3. **Nitro.** Ya no está bloqueado en contrarreloj: no es un ítem.
4. **Cuenta atrás.** La salida programada es idéntica en el entrenamiento y en la competencia.
5. **Caché.** Corre en paralelo y es 2,2× más rápida por episodio, con un resultado idéntico verificado array por array.
6. **`configs/evaluation.json`.** Restaurado al original del profesor (lighthouse con tux; alguien del equipo lo había cambiado a snowmountain con beastie).
7. **Autorrecuperación de PPO.** Si un simulador nativo muere de madrugada, PPO descarta ese rollout, reinicia los simuladores y sigue (hasta 5 caídas seguidas). Los checkpoints se guardan cada 15 min.
8. **Caché robusta.** Reintenta el renombrado cuando Windows o el antivirus bloquean la carpeta, y salta los episodios abortados antes del GO (~10).

## Pendiente o ideas para más adelante

- Si el PPO se estanca, el siguiente paso es un **profesor con estado** (PPO sobre el vector privilegiado, sin renderizar) destilado a píxeles con DAgger. Es la receta de *Learning by Cheating*.
- 48 episodios grabados a 30 o 120 Hz quedaron fuera (6 % de los datos).
- Liga contra checkpoints propios: aporta poco mientras los rivales fuertes sean los bots Expert.

## Noche 2026-11-16: profesor con estado + DAgger

- **PPO v2** (`configs/main2.yaml`, 00:33–01:46, 495k pasos), comparado con la v1 (`main`, 1,32M pasos) en las últimas 30 actualizaciones:

  | Métrica | v1 | v2 |
  |---|---|---|
  | Fuera de pista | 34 % | 44 % |
  | Rescates por episodio | 13 | 24 |
  | Posición media | 4,6 | 5,3 |
  | race3 terminadas | 100 % | 67 % |
  | Victorias | 0 | 0 |

  La v2 no mejora a la v1, así que la detuve (checkpoint en `runs/ppo_rl/main2/last.pt`, ~u240).
- **Profesor con estado** (`teacher.py`): el afinado con estrategia evolutiva (`teacher_eval --tune 40 --pop 6 --both`) bajó el tiempo de vuelta de 144,9 % a 134,3 % del de la IA del juego en la iteración 27/40. Sigue en marcha y guarda en `teacher_params.json`.
- **DAgger** lanzado a las 01:47 (`python -m ppo_rl.dagger`, log `runs/night_logs/dagger.log`, run `runs/ppo_rl/dagger`):
  - Parte de `pretrain/bc.pt`.
  - Recarga solo `teacher_params.json` cuando el afinado mejora al profesor.
- **Evaluación del profesor afinado** (02:20, simulador sin gráficos, log `analysis/out/eval_tuned.log`):
  - **Vuelta en solitario, 20 pistas × 2 sentidos:** termina 39 de 40 vueltas (falla snowtuxpeak en reversa), con 2,7 % fuera de pista. El tiempo es 136,8 % del de la IA.
  - **Carrera contra 7 bots Expert:** 4 pistas × 2 seeds × posición de salida 0 y 7, 3 vueltas. La IA del juego en las mismas carreras sirve de referencia:

    | Conductor | Tiempo medio | Posición media | Victorias | Fuera de pista |
    |---|---|---|---|---|
    | Profesor | 187,7 s | 5,50 | 2 de 16 | 2,5 % |
    | IA del juego en nuestro kart | 188,1 s | 5,69 | 0 de 16 | 2,4 % |

  - En lighthouse el profesor tarda 117,6 s. El BC tardaba 123,4 s y el mejor bot ~114,5 s.
  - Conclusión: en carrera el profesor rinde igual que la IA del juego, así que es un buen objetivo para el DAgger.
- **DAgger a las 02:18:** 110k pasos, β ya en 0,05, error de giro en el buffer 0,075, sin rescates en varios episodios. Fuera de pista va ~20 % de media, frente a 34 % del PPO v1.
- **Memoria:** el DAgger usa ~8,6 GB de memoria privada y quedan ~0,9 GB libres de 16 GB. No se agranda el buffer y las pruebas en paralelo se limitan.
- **Prueba de manejo del DAgger** (03:45, ~445k pasos, copia en `runs/ppo_rl/dagger/policy_0345.pt`):
  - Mismo procedimiento que la del PPO v1: modo determinista, 40 s por pista, 9 pistas, solo en pista.
  - Log: `analysis/out/probe_dagger_0345.log`.

  | Modelo | Velocidad media | Fuera de pista | Rescates por minuto |
  |---|---|---|---|
  | PPO v1 | 14,2 m/s | 33,5 % | ~3,2 |
  | DAgger | 20,9 m/s | 6,6 % | 0,5 |

  - Lighthouse: 22,6 m/s y 1 % fuera de pista con DAgger, frente a 19,1 m/s y 20,6 % con PPO v1.
  - Durante el entrenamiento, en race3 contra 7 bots, la posición media sigue entre 6 y 7. Ganó el 20 % entre las iteraciones 361 y 420, con muestras pequeñas.
- **Segunda prueba de manejo del DAgger** (05:45, ~905k pasos, `policy_0545.pt`): 20,8 m/s, 5,7 % fuera de pista y 0,7 rescates por minuto. A las 03:45 marcaba 20,9 m/s, 6,6 % y 0,5. Ya está en meseta.
  - Mejora en abyss (de 17 % a 0 % fuera de pista) y en candela_city.
  - Empeora en gran_paradiso_island (de 0 % a 14 %) y en hacienda.
  - En el entrenamiento: 6–11 % fuera de pista y posición ~7 en race3. Va a la par del profesor, que queda 5,5.º de media contra los bots.
- **Fin del DAgger:** se detuvo a las 08:30 tras 1,53M pasos y 1498 iteraciones, sin caídas. El modelo final está en `runs/ppo_rl/dagger/policy.pt`.
- **Evaluación oficial** (09:00): 8 karts, Expert, 3 vueltas, seed 42, posición de salida 0. Resultados en `runs/official_eval/*_20261116`:

  | Modelo | lighthouse | zengarden | black_forest | Puesto medio |
  |---|---|---|---|---|
  | BC (antes) | 8.º, 123,4 s | | | |
  | DAgger 03:45 | 8.º, 118,4 s | 8.º, 202,8 s | 8.º, no terminó | 8,00 |
  | DAgger 05:45 | 4.º, 112,3 s | 7.º, 107,5 s | 8.º, 368,3 s | 6,33 |
  | **DAgger final** | **1.º, 114,1 s** | 7.º, 106,2 s | 8.º, no terminó | 5,33 |

  - El modelo final ganó en la configuración oficial. Con una sola seed no basta para afirmarlo, así que se repite lighthouse con las seeds 1–4.
  - black_forest sigue siendo un problema: es una pista larga y el profesor también es lento ahí (369 s, 7,25.º de media).
- **Lighthouse con 5 seeds** (42, 1, 2, 3, 4), configuración oficial. Log: `runs/night_logs/official_eval_lh_seeds.log`.

  | Modelo | Puestos | Puesto medio | Victorias | Tiempo medio |
  |---|---|---|---|---|
  | **DAgger final** | 1, 7, 8, 1, 4 | 4,2 | 2 de 5 | 116,2 s (mejor 108,7 s) |
  | DAgger 05:45 | 4, 8, 8, 8, 8 | 7,2 | 0 de 5 | |
  | Profesor con estado (referencia, sin gráficos) | | 4,25 | | 117,6 s |
  | BC (antes) | 8 | | | 123,4 s |

- **Modelo elegido: DAgger final.** Copia fija en `runs/ppo_rl/dagger/policy_final_20261116.pt`; manifiesto `ppo_rl/agent_dagger.json`.
- **Siguiente paso:** el alumno ya iguala al profesor, así que para ganar con constancia hay que mejorar al profesor. Opciones:
  - más velocidad en curvas y mejor uso de ítems y nitro;
  - afinarlo en carrera contra bots, no en vuelta en solitario;
  - un PPO corto partiendo del DAgger, con KL hacia él.

  black_forest y zengarden siguen flojos.

## 2026-11-22: motor con look_back, ítems hacia atrás, derrape planificado y experto RL

- **Motor nuevo del profesor** (`pysupertuxkart2 0.7.4+lookback.1`, toolkit 0.6.8, zip de 70 MB del 17-nov):
  instalado en `.venv`; `python -m stk_agent doctor --engine --look-back` pasa en Windows. Añade la acción
  opcional `look_back` (cámara trasera; con `fire` lanza bolos, tartas, desatascador y chicle hacia atrás).
  Respaldo del motor anterior en `../backup_engine_074`.
  - El motor nuevo es determinista (dos pasadas iguales) pero no idéntico al anterior: la IA en solitario
    sale 1,3 s más lenta por vuelta de media. Referencia regenerada: `analysis/out/ai_solo.json`.
- **Acción de la política: 6 dims** `[steer, lon, drift, fire, nitro, look_back]`. `look_back` se aplica solo en
  la primera mitad de la decisión (2 de 4 ticks), así el frame que ve la red siempre mira al frente. Los
  checkpoints de 5 acciones se cargan con `load_state_compat` (columna nueva a 0, sesgo −4).
- **Reglas de ítems de la IA Expert** portadas al profesor (`teacher.use_item`, leídas de
  `SkiddingAI::handleItems` en el código fuente del motor). 72 carreras (8 karts, 3 vueltas, lighthouse,
  zengarden, scotland, hacienda; 6 seeds × salidas 0, 3, 7):

  | Uso de ítems | Puesto medio | Victorias | Lighthouse (puesto) |
  |---|---|---|---|
  | Disparar en cuanto se tiene (antes) | 5,07 | 18 % | 4,94 |
  | Reglas de la IA, solo hacia delante | 5,12 | 18 % | 3,89 |
  | Reglas de la IA + hacia atrás (`look_back`) | **4,47** | **26 %** | **3,00** |

- **Derrape planificado** (`skid_mode=1`). Del `kart_characteristics.xml`: soltar un derrape de ≥ 1 s da
  +4,5 m/s durante 3 s (≥ 3 s: +6,5 m/s durante 4 s) sobre una velocidad máxima de 25 m/s. Medido en el
  simulador: derrapando, el giro real queda en ±[0,2, 0,8] del máximo hacia el lado del derrape; el profesor
  invierte ese mapa para seguir su trayectoria. Vuelta en solitario (40 = 20 pistas × 2 sentidos):
  velocidad media 21,9 → 22,9 m/s sin afinar; scotland 53,2 → 46,2 s. Con ello el profesor queda ≈ IA en
  solitario (103 % de su tiempo, con tope de 150 % por pista).
- **Memoria.** El buffer del DAgger guarda un frame por muestra e índices del stack (27,6 kB/muestra, 4× menos).
  Guardián: si la RAM libre baja de 0,6 GB tres iteraciones seguidas, guarda y sale. Saltó una vez (02:34) al
  coincidir el DAgger con el afinado y una prueba del experto; se relanzó desde `last.pt`.
- **Experto RL** (`ppo_rl/expert.py`): PPO con estado privilegiado en el simulador sin gráficos, política
  residual sobre el profesor programado (con la red a cero es el profesor). Objetivo: superar a los bots con
  margen y luego usarlo de profesor del DAgger. Pendiente de lanzar al terminar el afinado `tune3`.
- **Profesor v2 completo** (derrape planificado + ítems con `look_back`, afinado `tune3`), mismas 72 carreras:

  | Profesor | Puesto medio | Victorias | Tiempo medio |
  |---|---|---|---|
  | v1, dispara en cuanto tiene ítem | 5,07 | 18 % | 134,8 s |
  | v1 + reglas de ítems con `look_back` | 4,47 | 26 % | 134,4 s |
  | **v2: + derrape planificado** | **2,38** | **65 %** | **126,4 s** |

  Por pista (v2): hacienda 1,67 (83 % victorias), scotland 1,56 (78 %), lighthouse 3,00 (61 %), zengarden 3,28 (39 %).
  Desde las 03:03 el DAgger v2 imita a este profesor.
- **Experto RL, primera medida** (04:40, 4,4 M pasos en 1 h): puesto 2,54 y 65 % de victorias en las 72 carreras
  (profesor: 2,38 y 65 %). Todavía no lo supera; sigue entrenando con 4 actores.
- **Alumno DAgger v2, primera medida oficial** (04:45, 420k pasos; 1 h 40 min imitando al profesor con derrape):
  lighthouse, 5 seeds, puestos 5, 1, 1, 8, 8 (media 4,6); mejor carrera 104,7 s (el alumno del 16-nov: 108,7 s),
  peor 133,9 s. VRAM total de la GPU durante la evaluación, con el DAgger entrenando a la vez: 4,1 GB.
- **SkidTracker** (05:00): la red predice siempre el giro "normal" y una regla fija lo convierte al giro del motor
  mientras derrapa. El profesor ejecutado así rinde igual en las 72 carreras (2,38 / 69 % frente a 2,32 / 67 %
  directo). Con el cambio, y con `kart: tux` fijo, el error de giro del alumno bajó de 0,10 a ~0,08 al reanudar.
- **Alumno DAgger v2 a las 05:40** (600k pasos): lighthouse oficial, 5 seeds → puestos 8, 1, 1, 1, 1 (80 % de
  victorias; tiempos 121,4 / 110,7 / 105,0 / 111,6 / 103,7 s). La seed 42 queda 8.ª: la traza
  (`analysis/trace_race.py`) muestra 3 explosiones y 2 aplastamientos por ítems de los bots.
- **Dos fallos de despliegue corregidos** (06:00): (1) el agente disparaba siempre, porque `fire` se entrenaba con
  máscara de "tiene ítem" y al desplegar no hay máscara; ahora se entrena sin máscara. (2) Rescate: se añadió
  una regla por velocidad estimada por la propia red (MAE ≈ 2 m/s frente a la real), porque en una pasada el
  kart estuvo 50 s atascado sin pedir rescate.
- **Ruido del banco de pruebas:** las carreras con bots no son deterministas; el mismo profesor v2 dio 2,32,
  2,38 y 2,01 de puesto medio en tres pasadas de las 72 carreras.
- **Profesor v3 / v3t** (07:35): recoge nitro y cajas y esquiva plátanos, con ajustes por pista elegidos en
  24 carreras por pista (`analysis/pertrack_select.py`). 144 carreras de referencia:

  | Profesor | Tiempo medio | Puesto medio | Victorias |
  |---|---|---|---|
  | v2 (derrape + ítems) | 126,4 s | 2,24 | 66 % |
  | v3 (recoge y esquiva en todas) | 125,9 s | 2,40 | 64 % |
  | **v3t (por pista)** | **124,7 s** | **2,15** | **70 %** |

  En lighthouse (72 carreras) v2 sigue mejor (108,6 s, 1,88, 76 %) que v3t (110,5 s, 2,47, 60 %), así que el
  DAgger usa desde las 07:47 `v3u` = v3t con lighthouse en parámetros v2.
- **Alumno a las 07:45** (990k pasos): lighthouse oficial, 8 seeds → puestos 1, 3, 5, 8, 1, 1, 1, 1 (5 victorias;
  seed 42: 1.º con 109,8 s). Una carrera (seed 3) con 265,9 s por un atasco sin rescate.
- **Rescate del agente recalibrado** (08:25) con datos reales de atasco: media de la velocidad estimada por la red
  en 4 s < 6,5 m/s. Atasco máximo en la prueba: 3,3 s (antes 84 s).
- **Lighthouse en detalle** (08:30): vuelta en solitario del profesor 32,3 s (salida) y 31,9 s (lanzada) frente a
  33,9 y 34,2 s de la IA (`analysis/lap_compare.py`); en carrera de 8 pierde ~9 s por ataques: 0,9 frenazos en
  seco, 0,5 paracaídas, 0,2 aplastamientos y 0,1 bombas por carrera (`analysis/hit_stats.py`).
- **Afinado específico de lighthouse** (`teacher_eval --tune-track lighthouse`, 40 iteraciones). 72 carreras de 8 karts:

  | Profesor en lighthouse | Tiempo medio | Puesto medio | Victorias | Vuelta lanzada |
  |---|---|---|---|---|
  | v3u (parámetros generales v2) | 108,6 s | 1,56 | 81 % | 31,9 s |
  | **v3u_lh (afinado para la pista)** | **103,0 s** | **1,07** | **94 %** | **30,1 s** |

  El DAgger lo usa desde las 08:41. Se lanzó el mismo afinado para las otras 19 pistas (`teacher_params_v4.json`).
- **Alumno de las 07:45 con el rescate nuevo** (08:50): lighthouse oficial, 8 seeds → puestos 1, 8, 1, 1, 1, 6, 4, 1
  (5 victorias; tiempos 99,0 / 125,1 / 106,6 / 103,7 / 104,9 / 121,2 / 120,6 / 100,2 s). Con el rescate anterior:
  1, 3, 5, 8, 1, 1, 1, 1 con una carrera de 265,9 s. La peor carrera pasa de 265,9 s a 125,1 s.
- **Alumno a las 09:40** (1,34 M pasos; una hora imitando al profesor afinado para lighthouse): lighthouse oficial,
  8 seeds → puestos 1, 1, 1, 1, 7, 1, 1, 1 (**7 victorias de 8**; tiempos 111,3 / 115,2 / 105,5 / 108,5 / 117,7 /
  108,8 / 100,9 / 98,3 s). Evolución del alumno en lighthouse oficial esta noche:

  | Hora | Pasos | Puestos | Victorias |
  |---|---|---|---|
  | 16-nov (DAgger v1) | 1,53 M | 1, 7, 8, 1, 4 | 2 de 5 |
  | 04:45 | 0,42 M | 5, 1, 1, 8, 8 | 2 de 5 |
  | 05:40 | 0,60 M | 8, 1, 1, 1, 1 | 4 de 5 |
  | 07:45 (rescate nuevo) | 0,99 M | 1, 8, 1, 1, 1, 6, 4, 1 | 5 de 8 |
  | **09:40** | 1,34 M | 1, 1, 1, 1, 7, 1, 1, 1 | **7 de 8** |

- **Afinado por pista, primeras validaciones** (24 carreras de 8 karts por pista): xr591 de 188,6 s y puesto 5,12 a
  172,6 s y 1,58; zengarden de 96,7 s y 2,71 a 94,5 s y 2,21. El DAgger usa estos ajustes desde las 09:56.
- **Alumno fuera de lighthouse** (10:40, 1,52 M pasos; carrera oficial, seeds 1 y 2):

  | Pista | Puestos | Tiempos |
  |---|---|---|
  | hacienda | 1, 1 | 149,3 / 135,0 s |
  | black_forest | 1, 1 | 361,3 / 333,3 s |
  | scotland | 8, 1 | 165,2 / 145,5 s |
  | zengarden | 8, 7 | 116,9 / 106,5 s |
  | xr591 | 7, 7 | 201,2 / 196,8 s |
  | snowtuxpeak | 8, 8 | 159,8 / 173,5 s |

  El profesor gana en snowtuxpeak ~90 % (122 s) y en xr591 62 % (173 s): en esas pistas el alumno aún no lo alcanza.
  Desde las 11:18 esas pistas pesan el doble en el entrenamiento. Validación del afinado de minigolf: de 117,6 s y
  puesto 4,54 a 112,0 s y 2,62.
- **Profesor v4** (afinado por pista en 8 de 20 pistas hasta las 11:40), 144 carreras de referencia: 120,7 s,
  puesto 1,33, 89 % de victorias (lighthouse: 100,8 s, 1,08, 92 %). La regla de escudo preventivo (`defend_mode=1`)
  no mejora (122,9 s, 1,56, 82 %) y queda desactivada.
- **13:25: todo detenido a pedido del usuario.** DAgger v2 en 2,02 M pasos (checkpoint 13:24). El alumno de las 12:40
  dio en lighthouse oficial 6, 1, 5, 1, 5, 2, 1, 1 (4 de 8) frente a 7 de 8 del de las 09:40; la comparación con
  16 seeds quedó a medias. Modelo recomendado por ahora: `runs/ppo_rl/dagger2/policy_0940.pt`.
- Confirmación con 16 seeds nuevas (8-23) del alumno de las 09:40: **12 victorias de 16, puesto medio 1,69**; victorias en 95,6-111,6 s.

## 2026-11-26: formato de liga (mangas de 4 agentes), entrega y especialista en lighthouse

- **Formato probable:** `stk_agent league`: mangas de 4 agentes en los puestos 0-3 (rotando), 4 bots Expert, todos los
  agentes con tux; cuenta el puesto entre los 8.
- **Selección de modelo con 16 seeds nuevas (lighthouse oficial, seeds 8-23):**

  | Modelo (22-nov) | Victorias | Puesto medio | Nota |
  |---|---|---|---|
  | `policy_0940` | 12 de 16 | 1,69 | sumando las 8 primeras: 19 de 24 |
  | `policy_1240` | 9 de 16 | 2,56 | 13 de 24 en total |
  | `policy_1324` | 10 de 16 | 2,88 | una carrera de 265 s atascado |

- **Entrega autocontenida** (`make_entrega.py`): probada con `stk_agent play` desde fuera del repo. VRAM de la red:
  21 MiB asignados, 28 MiB reservados; 5,7 ms de cómputo por llamada.
- **Mangas reales de prueba** (nuestro `policy_0940` + BC + PPO v1 + DAgger v1 como rivales, lighthouse): tiempos del
  nuestro 117,4 / 106,7 / 99,1 / 118,5 / 118,0 s (puestos 2, 1, 1, 5, 5); solo contra bots en las mismas seeds 97,7 y
  100,8 s. El profesor, en 72 mangas simuladas con 3 rivales programados, no pierde: 100,2 s, puesto 1,26, 85 %.
- **Rivales simulados** (`rivals.py`), medidos como conductores: novato 123,9 s, medio 117,3 s, fuerte 110,2 s.
- **03:20: DAgger especialista `dagger_lh`** (solo lighthouse, condiciones de manga con 3 rivales tux simulados,
  cabeza `stall` para detectar atascos), partiendo de `policy_0940`.
- **Línea base en mangas** (03:47; `policy_0940` contra BC, PPO v1 y DAgger v1; 12 mangas = 3 seeds × 4 rotaciones):

  | Agente | Puesto medio (8 karts) | Entre agentes | Victorias | Tiempo medio |
  |---|---|---|---|---|
  | **`policy_0940`** | **1,17** | **1,00** | **11 de 12** | **105,3 s** |
  | DAgger v1 (16-nov) | 3,67 | 2,33 | 0 | 116,4 s |
  | BC | 7,08 | 3,42 | 0 | 126,4 s |
  | PPO v1 | 7,08 | 3,25 | 0 | 125,4 s |

- **Agente en CPU** (04:00): 3,5 ms por llamada (p95 7,9 ms) y gana su carrera de prueba; se puede entregar sin GPU.
- **Especialista de lighthouse tras 1 h** (`dagger_lh/policy_0350.pt`, con la cabeza `stall` activa): oficial, 16 seeds
  → 12 victorias, puesto medio 2,00 (victorias en 97,0-112,7 s); 12 mangas → 9 victorias, puesto medio 1,58, 102,8 s.
  Igual de fiable que `policy_0940` y algo más rápido cuando gana.
- **Profesor de lighthouse afinado en condiciones de manga:** sin mejora en 72 mangas nuevas (101,7 s y 83 % frente a
  101,1 s y 83 % del vigente; 7 de 72 carreras del vigente pasan de 110 s). Se descarta: el profesor programado está
  en su techo en esta pista.
- **05:15: DAgger mixto `dagger_mix`** (50 % lighthouse, 50 % otras pistas, condiciones de manga), desde el especialista.
- **Especialista de lighthouse tras 2,5 h** (`dagger_lh/policy_0520.pt`), lighthouse:

  | Modelo | Oficial, 16 seeds (8-23) | Mangas contra BC/PPO/DAgger v1 |
  |---|---|---|
  | `dagger2/policy_0940` (general, 22-nov) | 12 victorias, media 1,69 | 11 de 12, media 1,17, 105,3 s |
  | `dagger_lh/policy_0350` (1 h) | 12 victorias, media 2,00 | 9 de 12, media 1,58, 102,8 s |
  | **`dagger_lh/policy_0520` (2,5 h)** | **14 victorias, media 1,38** | 8 de 10 (faltan 2), victorias en 94-111 s |

  Carpeta `entrega/` generada con `policy_0520` en modo CPU y con la cabeza de atasco: `stk_agent play` → 1.º, 99,1 s.
- **06:20:** el DAgger mixto incorpora una cabeza que reconoce la pista (acierto 0,98-1,00), para poder usar el
  especialista solo en lighthouse.
- Mangas completas del especialista `policy_0520`: 10 victorias de 12, puesto medio 1,42, 102,6 s.
- **Agente con dos modelos** (06:55): reconoce la pista y usa el especialista en lighthouse. Primera prueba: lighthouse
  detectada con p = 0,97 y ganada en 104,9 s; en otras tres pistas la detección todavía no es fiable y el modelo
  mixto (30 min de entrenamiento) queda 8.º.
- **Detección de pista** (07:15, 80 salidas = 20 pistas × puestos 0-3, modelo mixto de 50 min): lighthouse 4 de 4 con p ≥ 0,95 y ningún falso "lighthouse" (máximo 0,38 fuera de ella).
- **Modelo mixto tras 2,7 h** (`dagger_mix/policy_0805.pt`, 50 % lighthouse), fuera de lighthouse, oficial, seeds 1-2:
  zengarden 7.º y 4.º, xr591 7.º y 7.º, snowtuxpeak 8.º y 8.º, scotland 7.º y 1.º, hacienda 1.º y 8.º, black_forest 1.º
  y 3.º. Sin mejora clara sobre el general del 22-nov: cada pista recibía solo el 2,6 % de los datos.
- **08:40:** nuevo reparto del mixto: lighthouse 10 % y el resto en proporción a los episodios humanos de la clase.
- **09:50: todo detenido a pedido del usuario.** Mixto en 790k pasos (checkpoint 09:50). Entrega vigente: `entrega/` con el especialista `dagger_lh/policy_0520.pt`.

## 2026-11-27: ítems hacia atrás "a ciegas" y más horas de especialista

- **Lanzar hacia atrás, medido con el profesor actual** (mangas con 3 rivales simulados; 72 en lighthouse + 144 en
  zengarden/scotland/hacienda/abyss por modo):

  | Regla de ítems | Lighthouse | Otras cuatro pistas |
  |---|---|---|
  | Solo hacia delante | 100,9 s, 1,22, 86 % | 127,2 s, 1,28, 87 % |
  | Hacia atrás apuntando con el estado | 100,8 s, 1,35, 85 % | 128,4 s, 1,44, 83 % |
  | Hacia atrás a ciegas (`items_mode=3`) | 100,3 s, 1,18, 88 % | 128,1 s, 1,35, 85 % |

  Iguales dentro del ruido: el profesor se escapa pronto y casi nunca tiene a nadie cerca detrás. Se adopta la regla a
  ciegas (suelta chicle y lanza bolos/tartas/desatascador hacia atrás si no hay blanco delante y no va último) porque
  es la que el alumno, que no ve detrás, puede imitar.
- 00:02: especialista `dagger_lh` reanudado (399k pasos); 00:33 reiniciado con el profesor de ítems a ciegas.
- 00:54: con la regla a ciegas el alumno reproduce el 99 % de los disparos del profesor y el 99 % de los de hacia atrás; dispara de más el 0,6 % de las veces que el profesor espera.
- **Especialista con 771k pasos** (`dagger_lh/policy_27_0155.pt`, 02:16): lighthouse oficial, 16 seeds → 15 victorias, puesto medio 1,06 (peor carrera: 2.º en 114,1 s).
- **Mangas del especialista de 771k pasos** (03:18): 11 victorias de 12, puesto medio 1,08, 100,6 s, siempre el mejor de
  los cuatro agentes. Evolución del especialista en lighthouse:

  | Especialista | Pasos | Oficial, 16 seeds | Mangas, 12 |
  |---|---|---|---|
  | `policy_0350` | 157k | 12 victorias, media 2,00 | 9 victorias, media 1,58, 102,8 s |
  | `policy_0520` | 391k | 14 victorias, media 1,38 | 10 victorias, media 1,42, 102,6 s |
  | **`policy_27_0155`** | **771k** | **15 victorias, media 1,06** | **11 victorias, media 1,08, 100,6 s** |

  `entrega/` regenerada con `policy_27_0155` (CPU): `stk_agent play` → 1.º en 97,4 s.
- 04:00: especialista parado en 1,13 M pasos (`policy_27_0355.pt`, en evaluación); reanudado el mixto `dagger_mix` (it 770).
- **Afinado por pista completo y validado** (05:18; 24 mangas por variante): 8 de las 10 últimas pistas conservan su
  ajuste (ganan entre 1 y 34 s por carrera: black_forest 322,5 s frente a 356,0 s; hacienda 132,5 frente a 143,9);
  cocoa_temple y snowmountain vuelven a los parámetros generales. El profesor gana el 83-100 % de esas mangas.
- **Especialista con 1,13 M pasos** (`policy_27_0355`): oficial 12 de 16, puesto medio 1,62.
- Mangas de `policy_27_0355`: 11 de 12 (media 1,08, 101,2 s). Total 23 de 28 frente a 26 de 28 de `policy_27_0155`: la entrega no cambia.
- **Trazas del modelo de la entrega** (18 carreras en lighthouse): 16 victorias; ~1,9 frenazos en seco por carrera frente
  a 0,9 del profesor; 14 de 31 frenazos localizados caen en los metros 100-125 y 150-211 de la pista.
- **Robustez del profesor de lighthouse ante temblor de volante** (48 mangas): σ = 0 → 101,8 s, 85 %; σ = 0,1 → 101,4 s,
  94 %; σ = 0,2 → 105,6 s, 75 %. Se reafina con σ = 0,2 para darle margen a la trazada.
- Reafinado robusto de lighthouse (σ = 0,2): sin mejora en 72 mangas (σ = 0,2: 106,2 s y 67 % frente a 104,9 s y 75 % del vigente). Descartado.
- Variantes del profesor de lighthouse con más margen en los recortes (48 mangas cada una, sin y con temblor): todas 1,4 a 7 s más lentas que el vigente (100,8 / 104,9 s). El profesor de lighthouse queda como está.
- **07:05:** el mixto llevaba 3 h estancado (buffer de 50k muestras = solo 4-6 pistas a la vez). Se reinicia con un buffer de 300k muestras en disco (7,7 GB, NVMe).
- 07:50: el guardián de RAM paró el mixto (el buffer mapeado en memoria contaba como RAM del proceso). Rehecho con lectura/escritura explícita de fichero (proceso en 1,5 GB) y relanzado a las 07:58.
- **10:00: entrenamiento parado por RAM** (el usuario usa la PC: Edge 5,6 GB; quedaban 0,58 GB). Mixto en 1,71 M pasos; con el buffer en disco ganaba 56-60 % de sus mangas de entrenamiento (antes 34-49 %).

## 2026-11-28: esquivar obstáculos

- **Qué golpea al profesor en lighthouse** (48 mangas con 3 rivales, `analysis/hit_stats.py`), por carrera: 0,40 plátanos
  pisados, 0,79 chicles pisados, 0,54 ítems de rivales, 0,60 aplastamientos, 0,94 frenazos en seco; 10,6 s por debajo de
  15 m/s. El estado del juego no incluye los proyectiles en vuelo, así que esos no se pueden etiquetar.
- **Más margen ante plátanos y chicles** (`avoid_margin` 0,33 → 2,0 m en lighthouse) y maniobra que busca el hueco libre
  entre varios obstáculos:

  | Profesor en lighthouse | Tiempo medio | Puesto medio | Chicles pisados | Tiempo lento |
  |---|---|---|---|---|
  | Antes (margen 0,33 m) | 102,3-103,2 s | 1,19-1,35 | 0,79 | 10,6 s |
  | Margen 2,0 m | 101,0-101,5 s | 1,08-1,15 | 0,35 | 8,1 s |

- **Esquivar karts más lentos:** peor en lighthouse (104,2 s y 67 % de victorias frente a 102,3 s y 78 %); descartado.
- 00:45: especialista de lighthouse reanudado (1,13 M pasos) con el profesor que esquiva.
- 02:25: especialista con 1,3 h del profesor que esquiva (`policy_28_0205`): oficial 14 de 16, media 1,44.
- 03:10: especialista parado en 1,61 M pasos (`policy_28_0305.pt`, en evaluación); reanudado el mixto (it 1730) con buffer en disco.
- **Especialista que esquiva** (`policy_28_0305`, 1,61 M pasos): oficial 12 de 16 (media 2,44); mangas 12 de 12 (media 1,00, 97,8 s).
- **Desempate en 24 mangas** (lighthouse, contra BC/PPO v1/DAgger v1): el especialista que esquiva (`policy_28_0305`)
  23 victorias, puesto medio 1,21, 99,4 s; el de la entrega (`policy_27_0155`) 22 victorias, puesto medio 1,17, 100,4 s.
  Empate; la entrega no cambia.
- **Modelo mixto con buffer en disco** (`dagger_mix/policy_28_0600.pt`, ≈ 2,1 M pasos), fuera de lighthouse, oficial,
  seeds 1-2:

  | Pista | 26-nov (`policy_0805`) | 28-nov (`policy_28_0600`) |
  |---|---|---|
  | zengarden | 7.º, 4.º | 4.º, 2.º |
  | xr591 | 7.º, 7.º | 8.º, 8.º |
  | snowtuxpeak | 8.º, 8.º | 8.º, 4.º |
  | scotland | 7.º, 1.º | 1.º, 8.º |
  | hacienda | 1.º, 8.º | 4.º, 1.º |
  | black_forest | 1.º, 3.º | 1.º, 1.º |
  | abyss | sin medir | 1.º, 1.º |
  | cocoa_temple | sin medir | 1.º, 1.º |

  16 carreras: 8 victorias, puesto medio 3,38.
- **Detección de pista del agente de dos modelos** (160 salidas = 20 pistas × puestos 0-3 × 2 seeds): 159 correctas,
  1 dudosa, 0 equivocadas; lighthouse 8 de 8; ningún falso "lighthouse".
- **07:00: la entrega pasa a llevar dos modelos** (`entrega/`: mixto `policy_28_0600` + especialista de lighthouse
  `policy_27_0155`). Validación: lighthouse 8 seeds → 6 victorias (1, 3, 5, 1, 1, 1, 1, 1), especialista elegido 8 de 8;
  cocoa_temple 1.º, hacienda 1.º, abyss 8.º (238,4 s). `stk_agent play`: 1.º en 96,6 s.
- **08:10: todo detenido a pedido del usuario.** Mangas de la entrega fuera de lighthouse: abyss 4 de 4 victorias (149-162 s; mejor rival 176-190 s), cocoa_temple 2 de 2 (150-152 s; mejor rival 174-180 s).

- **28-nov 13:45. Mangas de la entrega de dos modelos fuera de lighthouse** (`heat_eval`, contra bc/ppo1/dagger1, seed 1,
  4 rotaciones de salida): abyss 4 de 4 victorias (154,7 s; mejor rival 181,7 s) · cocoa_temple 2 de 2 · hacienda 4 de 4
  (137,0 s; rival 153,8 s) · scotland 2 de 4 (1.º, 1.º, 4.º, 5.º; 162,8 s; primero entre agentes en 3 de 4).
- **28-nov 13:00. DAgger mixto:** buffer en disco persistente entre paradas (`buffer_frames.meta.pt`), registro por
  episodio (`dagger_mix/episodes.jsonl`) y pesos de pista adaptativos (`--adapt-tracks 4`: hasta 4× más carreras donde
  el alumno queda peor). Primeras 25 carreras: snowmountain 8.º y 8.º (3 rescates cada una), el resto 1.º-3.º.

- **28-nov 17:05. Mixto `dagger_mix/policy_28_1635.pt`** (2,93 M pasos; 3,4 h con pesos de pista adaptativos), oficial,
  seeds 1-2, salida 0: zengarden 6,7 · xr591 8,8 · snowtuxpeak 1,7 · scotland 1,1 · hacienda 2,1 · black_forest 1,2 ·
  abyss 4,1 · cocoa_temple 2,1 → 7 victorias de 16, media 3,31 (`policy_28_0600`: 8 de 16, 3,38). snowmountain 5,1 ·
  minigolf 3,8. Sin mejora clara: la entrega no cambia.
- **28-nov 17:15. Nuevo run `dagger_flojas`:** segundo modelo solo para fortmagma, minigolf, olivermath, snowmountain,
  snowtuxpeak, stk_enterprise, xr591 y zengarden (parte de `dagger_mix/policy_28_1710.pt`, 3,00 M pasos). En el
  entrenamiento del mixto el alumno quedaba 4.º-8.º en ellas (puesto medio reciente, con 3 rivales programados):
  olivermath 7,0 · xr591 7,0 · stk_enterprise 6,6 · fortmagma 5,3 · minigolf 5,2 · snowtuxpeak 5,0 · snowmountain 4,2 ·
  zengarden 4,0; en las otras 12 pistas, 1,0-2,5.
- **28-nov 18:00. Entrega actual (principal `dagger_mix/policy_28_0600`) en las 8 pistas flojas**, oficial, seeds 1-2,
  salida 0: fortmagma 8, 6 · olivermath 8, 8 · stk_enterprise 8, 8 · snowmountain 8, 8 · minigolf 1, 7 · zengarden 4, 2 ·
  xr591 8, 8 · snowtuxpeak 8, 4 → 1 victoria de 16, puesto medio 6,94. Referencia para el modelo `dagger_flojas`.
- **28-nov 21:45. Modelo de pistas flojas `dagger_flojas/policy_28_2030.pt`** (440k pasos desde el mixto), oficial,
  seeds 1-4, salida 0, 4 carreras por pista: snowmountain 2,0 · snowtuxpeak 2,75 · xr591 4,0 · zengarden 4,0 ·
  minigolf 4,75 · stk_enterprise 7,25 · fortmagma 7,0 · olivermath 7,5 → 8 victorias de 32, media 4,91. La entrega
  (principal mixto) en las mismas carreras: 7,25 · 6,75 · 8,0 · 5,5 · 5,5 · 8,0 · 7,5 · 6,25 → 2 de 32, 7,06.
  Se usa como especialista en las 7 primeras (olivermath sigue con el principal).
- **28-nov 22:35. Entrega de TRES modelos** (`Proyecto/entrega/`): principal `dagger_mix/policy_28_0600` + lighthouse
  `dagger_lh/policy_27_0155` + flojas `dagger_flojas/policy_28_2030` (7 pistas). `track_detect_test` seeds 1-2: 160 de
  160 correctas, 0 dudosas. Lighthouse 4 de 4 oficiales; `stk-agent play` (seed 42): 1.º en 94,4 s, 3,5 ms/llamada.
- **29-nov 01:20. Afinado ES del profesor por pista con rivales (4 carreras por candidato) → no generaliza.** En 24
  carreras nuevas por pista: fortmagma 148,9 → 149,8 s (puesto 2,42 → 2,54); stk_enterprise 181,6 → 187,6 s (1,38 →
  1,79). Se descarta. (Ojo: con 24 carreras el profesor actual en stk_enterprise gana el 79 %, no el 50 % de la muestra
  de 4.)
- **29-nov 03:55. Entrega actualizada: flojas `dagger_flojas/policy_29_0240`** (1,09 M pasos) en 8 pistas (también
  olivermath). Oficial seeds 1-4 en las flojas: 10 de 32, media 4,06 (antes 28_2030: 8 de 32, 4,91; el principal: 2 de
  32, 7,06). Validación: detección 159/160 (1 dudosa → principal), lighthouse 4 de 4, `stk-agent play` 1.º en 99,7 s.
- **29-nov ~01:30. Mangas en lighthouse contra 3 modelos propios tan rápidos como el nuestro** (seeds 1-2): la entrega
  gana 5 de 8 (104,5 s); las derrotas vienen de yunque/paracaídas lanzados al líder y de choques al inicio.
- **29-nov 07:00. Mangas de la entrega nueva contra bc/ppo1/dagger1** (seed 1, 4 rotaciones): snowmountain 4 de 4
  victorias (141,1 s; `op_dagger1` 162,5 s) · xr591 1.º, 2.º, 4.º, 5.º (189,6 s), **primera entre los agentes en las 4**
  (`op_dagger1` 245,4 s y no termina 1 de 4; ppo1 y bc no terminan ninguna).
- **29-nov 08:40. `dagger_flojas/policy_29_0740`** (1,64 M pasos), oficial seeds 1-4 en las 8 flojas: 6 de 32, media
  4,66 (la de la entrega, `policy_29_0240`, 1,09 M pasos: 10 de 32, 4,06). Peor sobre todo en snowtuxpeak (6,5 frente
  a 1,5). No se cambia la entrega.
- **29-nov 12:30. Pulido de flojas (lr 1e-4 desde `policy_29_0240`), `dagger_flojas_pulido/policy_29_1135`**: oficial
  seeds 1-4 en las 8 flojas 11 de 32, media 3,75 (entrega 10 de 32, 4,06): dentro del ruido. Zengarden con 8 carreras:
  3,5 frente a 5,0. No se cambia. **Entrega congelada** (principal mixto 28_0600 + lighthouse 27_0155 + flojas 29_0240).
- **29-nov 13:40. Arreglo de detección (ventana deslizante) e instalación final**: en la liga oficial un kart pegado
  delante en la salida hacía fallar la detección de lighthouse (conducía el principal). Con ventana deslizante:
  detección 160/160; liga oficial 4 agentes: lighthouse 4 de 4 victorias, snowmountain 2 de 4, abyss 3 de 4 (y un 2º).
  Mismos pesos. Entrega final "Deep Prompting" en `Proyecto/entrega` (copia anterior: `entrega_29_ventana_fija`).
- **30-nov 12:15. Zip de entrega `Proyecto/deep_prompting.zip`** (formato del profesor: agent.json, agent.py, tuxnet/,
  weights/, requirements.txt). Probado descomprimido con `stk-agent play`, 8 karts, bots en dificultad 0 (Fácil):
  hacienda 1.º (202,6 s) y scotland 1.º (227,0 s). Nuestros tiempos son ~65 s mayores que en Expert (137 / 163 s):
  probablemente la dificultad también reduce la velocidad de nuestro kart (no verificado en el motor). 3,5 ms por decisión de media.
