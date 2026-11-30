# Plan de mejora continua (bitácora de trabajo de Claude)

Entrega: 30 de noviembre. Reglas del profesor: agente de deep learning, solo imágenes, conducción
autónoma, máximo 5 GB de VRAM en ejecución. Se compite contra los agentes de los otros grupos.
El usuario puede parar todo con Ctrl+C (una vez) en la ventana; todo debe reanudarse desde checkpoint.
Cuidar RAM (16 GB) y VRAM (8 GB): no más de 4 simuladores con gráficos a la vez.

## Estado (actualizar en cada revisión)

### Sesión del 28-nov (lo más reciente; leer primero)

**Pedido del usuario (27-nov noche):** continuar el entrenamiento; importa aprender a ESQUIVAR lo que le lanzan y los
obstáculos de delante; hay que ganar. Entrega: 30-nov. Sigue sin saberse en qué pistas será la liga.

**Estado 28-nov 00:50**

- **Entrega vigente:** `Proyecto/entrega/` = especialista `dagger_lh/policy_27_0155.pt` (CPU, `use_stall`): lighthouse 26
  victorias de 28 (15 de 16 oficiales, 11 de 12 mangas).
- **Esquivar, qué hay y qué no:**
  - El estado del juego (WorldState) NO trae los proyectiles en vuelo (bolos, tartas): no se pueden etiquetar ni, por
    tanto, enseñar a esquivarlos. Lo que sí trae son los obstáculos en el suelo (plátanos, chicles) y los karts.
  - Medido en lighthouse con `analysis/hit_stats.py` (48 mangas, ahora atribuye cada golpe): por carrera el profesor
    pisaba 0,40 plátanos y 0,79 chicles (su ajuste de pista tenía `avoid_margin` 0,33 m), recibía 0,54 ítems de rivales,
    0,60 aplastamientos y 0,94 frenazos en seco; ~10,6 s por debajo de 15 m/s.
  - **Adoptado: `avoid_margin = 2.0` en lighthouse** + maniobra nueva en `teacher._item_target` (con varios obstáculos
    juntos pasa por el hueco libre más cercano a la trazada). 48-72 mangas por variante: tiempo 102,3-103,2 s →
    101,0-101,5 s; chicles pisados 0,79 → 0,35; puesto 1,19-1,35 → 1,08-1,15. Copia anterior de parámetros:
    `teacher_params_antes_esquivar_28nov.json`.
  - Esquivar karts lentos (`avoid_kart`, nuevo, desactivado): PEOR en lighthouse (104,2 s y 67 % frente a 102,3 s y
    78 %). Se deja en 0.
- **Corriendo:** especialista `dagger_lh` reanudado 00:45 en it 1100 (1,13 M pasos) con ese profesor
  (`run_dagger.ps1 -Run dagger_lh`; log `runs/night_logs/dagger_lh.log`).
- **Horario de la noche:**
  1. Especialista hasta ~03:45 (3 h aprendiendo a esquivar). Entonces parar tras iteración múltiplo de 10, copiar
     `policy.pt` → `policy_28_0345.pt` (manifiesto con `use_stall: true`, como `agent_dagger_lh_27_0155.json`) y lanzar
     el mixto: `run_dagger.ps1 -Run dagger_mix -Buffer 300000 -Disk` (reanuda en it 1730, 1,77 M pasos).
  2. Con el mixto corriendo, evaluar `policy_28_0345`: 16 oficiales (seeds 8-23) + 12 mangas contra bc/ppo1/dagger1
     (seeds 1 2 3). Referencia de la entrega: 15 de 16 (1,06) y 11 de 12 (1,08, 100,6 s). Si iguala o mejora (≥ 26 de
     28) pasa a la entrega (`make_entrega ... --device cpu --use-stall --force` + `stk_agent play`).
  3. Por la mañana: medir el mixto fuera de lighthouse (`official_eval` zengarden xr591 snowtuxpeak scotland hacienda
     black_forest abyss cocoa_temple, seeds 1 2, salida 0; referencia `policy_0805`: 7,4 · 7,7 · 8,8 · 7,1 · 1,8 · 1,3).
     Si mejora claramente, preparar la entrega de dos modelos (ver sesión del 26-nov) y repetir `track_detect_test`.

- 02:25. Evaluación intermedia del especialista con el profesor que esquiva (`dagger_lh/policy_28_0205.pt`, 1,41 M pasos,
  1,3 h con ese profesor): oficial lighthouse 16 seeds → 14 victorias, media 1,44 (malas: 7.º 126,0 s y 2.º 121,1 s).
  Dentro del ruido respecto a la entrega (15 de 16). Sigue el horario: a las ~03:45 parar, copiar `policy_28_0345.pt`,
  lanzar el mixto y evaluar 16 oficiales + 12 mangas.

- 03:10. **Cambio hecho (40 min antes de lo previsto).** Especialista parado en it 1570 (1,61 M pasos; 2,3 h con el
  profesor que esquiva; `dagger_lh/last.pt` 03:05, copia `policy_28_0305.pt`, manifiesto `agent_dagger_lh_28_0305.json`).
  **Corriendo ahora: mixto `dagger_mix`** (`run_dagger.ps1 -Run dagger_mix -Buffer 300000 -Disk`, reanudado en it 1730;
  log `runs/night_logs/dagger_mix.log`). En segundo plano: evaluación de `policy_28_0305` (16 oficiales + 12 mangas →
  `runs/night_logs/eval_lh_28_0305_lh16.log`, `heats_lh_28_0305.log`). Regla: pasa a la entrega solo si ≥ 26 de 28.

- 04:21. **`dagger_lh/policy_28_0305.pt` (el que esquiva; 1,61 M pasos): oficial 12 de 16 (media 2,44; malas 8,5,8,6) y
  mangas 12 de 12 (media 1,00, 97,8 s: el mejor resultado en mangas hasta ahora).** La entrega (`policy_27_0155`):
  oficial 15 de 16, mangas 11 de 12 (100,6 s). Como la liga son mangas, en curso 12 mangas MÁS por modelo (seeds 4 5 6;
  `heat_eval` es reanudable y acumula en `runs/heats/lh_<modelo>/heats.json`; logs `heats_lh_*_b.log`).
  **Decisión al terminar (24 mangas por modelo):** entregar el de mejor puesto medio en mangas; si empatan (diferencia
  < 0,1), quedarse con `policy_27_0155` (mejor en oficiales).

- 05:57. **24 mangas por modelo (lighthouse, contra bc/ppo1/dagger1):** `policy_28_0305` (esquiva) 23 victorias, puesto
  medio 1,21 (un 6.º), 99,4 s · `policy_27_0155` (entrega) 22 victorias, puesto medio 1,17 (peor: 4.º), 100,4 s.
  Empate (diferencia 0,04 < 0,1) → **la entrega NO cambia** (`policy_27_0155`: además 15 de 16 oficiales frente a 12 de
  16). Alternativa lista si se quiere el que esquiva: `dagger_lh/policy_28_0305.pt`.
- 06:00. En curso (segundo plano): mixto `dagger_mix/policy_28_0600.pt` (≈ 2,1 M pasos) fuera de lighthouse, oficial,
  8 pistas × seeds 1-2, salida 0 → `runs/night_logs/eval_mix_28_0600_otras.log`. Referencias: `policy_0805` (26-nov):
  zengarden 7,4 · xr591 7,7 · snowtuxpeak 8,8 · scotland 7,1 · hacienda 1,8 · black_forest 1,3.
  **Si mejora claramente** (p. ej. media ≤ 3,5 en esas 6): preparar entrega de dos modelos
  (`make_entrega --policy <mixto> --specialist lighthouse=runs/ppo_rl/dagger_lh/policy_27_0155.pt --out ../entrega_dos
  --name tux_dagger --device cpu --use-stall --force`), pasar `analysis/track_detect_test.py ../entrega_dos/agent.json`
  (ningún falso "lighthouse") y medir en lighthouse (8 oficiales) que rinde como el especialista solo.

- 06:29. **Mixto `dagger_mix/policy_28_0600.pt` (≈ 2,1 M pasos, buffer en disco) fuera de lighthouse, oficial, seeds 1-2,
  salida 0:** zengarden 4,2 · xr591 8,8 · snowtuxpeak 8,4 · scotland 1,8 · hacienda 4,1 · black_forest 1,1 · abyss 1,1 ·
  cocoa_temple 1,1 → **16 carreras: 8 victorias, puesto medio 3,38** (en las 6 pistas comparables: 4,25 frente a 4,83 el
  26-nov). Gana en las pistas más usadas del curso (abyss, cocoa_temple, black_forest). Siguen mal xr591 y snowtuxpeak.
- 06:45. **Candidata de entrega con dos modelos: `Proyecto/entrega_dos/`** (principal = `dagger_mix/policy_28_0600.pt`,
  especialista de lighthouse = `dagger_lh/policy_27_0155.pt`; CPU, `use_stall`; 14,4 MB).
  `analysis/track_detect_test.py ../entrega_dos/agent.json --seeds 1 2`: **159 de 160 salidas correctas, 1 dudosa
  (fortmagma 0,74), 0 equivocadas; lighthouse 8 de 8 con p = 1,00; ningún falso "lighthouse".**
  En curso: validación en carrera (`runs/night_logs/eval_entrega_dos_lh.log`: lighthouse 8 seeds; debe dar como el
  especialista, ≥ 6 de 8, y el log del agente decir "modelo: especialista" las 8 veces;
  `eval_entrega_dos_otras.log`: abyss, cocoa_temple, hacienda desde la salida 2, "modelo: principal").
  **Si pasa:** `Proyecto/entrega/` pasa a ser la de dos modelos (guardar la actual como `entrega_solo_lighthouse/`):
  rinde igual en lighthouse y mucho mejor en cualquier otra pista (el especialista solo no sabe conducirlas).

- **07:00. ENTREGA NUEVA: `Proyecto/entrega/` = DOS MODELOS** (principal `dagger_mix/policy_28_0600.pt` + especialista de
  lighthouse `dagger_lh/policy_27_0155.pt`; CPU, `use_stall`; 14,4 MB). Validación en carrera: lighthouse 8 seeds →
  1,3,5,1,1,1,1,1 (6 victorias; seed 42 en 95,3 s), "modelo: especialista" 8 de 8; abyss 8.º (238,4 s, carrera mala),
  cocoa_temple 1.º, hacienda 1.º desde la salida 2, "modelo: principal". `stk_agent play` desde fuera del repo: 1.º en
  96,6 s, 3,3 ms por llamada. La anterior (solo especialista) queda en `Proyecto/entrega_solo_lighthouse/`.
  Para regenerarla con un mixto mejor: `python -m ppo_rl.make_entrega --policy <mixto.pt> --specialist
  lighthouse=runs/ppo_rl/dagger_lh/policy_27_0155.pt --out ../entrega --name tux_dagger --device cpu --use-stall --force`
  y repetir `track_detect_test` + `stk_agent play`.
- **08:10. TODO DETENIDO por el usuario. Revisión horaria BORRADA.** Mixto parado limpio (`dagger_mix/last.pt`); reanudar con `run_dagger.ps1 -Run dagger_mix -Buffer 300000 -Disk`. Mangas de la entrega a medias: abyss 4 de 4 victorias, cocoa_temple 2 de 2; hacienda y scotland sin hacer.
- **13:00. REANUDADO por el usuario ("sigue"). Revisión horaria activa (minuto :17).**
  - **Corriendo: mixto `dagger_mix`** desde it 2410 con el comando NUEVO
    `run_dagger.ps1 -Run dagger_mix -Buffer 300000 -Disk -Adapt 4` (usar SIEMPRE este; log `runs/night_logs/dagger_mix.log`).
  - **Cambios en `dagger.py` / `vec_env.py`** (copias previas `*_antes_adapt_28nov.py.bak`):
    1. **Buffer en disco persistente:** en cada checkpoint se guardan los metadatos (`buffer_frames.meta.pt`); al reanudar
       dice "buffer recuperado: N muestras" y sigue donde quedó (antes cada parada tiraba ~1 h de muestras). Tras
       recuperar no se muestrea una franja de 16 384 muestras tras el cursor (frames más nuevos que sus etiquetas si el
       proceso murió entre checkpoints). Probado con un test sintético.
    2. **Pesos de pista adaptativos (`--adapt-tracks 4`):** cada episodio se apunta en `dagger_mix/episodes.jsonl`
       (pista, puesto, tiempo, rescates); el peso de cada pista se multiplica por `1 + 0,5·(puesto medio de sus últimas 6
       carreras − 1)`, entre 1 y 4 (sin datos: 2; lighthouse: 1). Así xr591 y snowtuxpeak (7.º-8.º, con solo 1,8 % y
       3,7 % de las carreras) reciben hasta 4× más. Cada 30 iteraciones el log imprime "pistas (puesto medio reciente)".
    3. Con el buffer casi vacío se hacen menos minibatches (proporcional a `buffer/60000`, mínimo 8) para no
       sobreajustar a las 4 primeras carreras.
  - **OJO, parada:** `ctrlc.py` (y Ctrl+C en la ventana) mata el proceso sin ejecutar el guardado final: lo que queda es
    el último checkpoint (cada 10 iteraciones, ~4 min). Para parar sin perder nada: esperar a una iteración múltiplo
    de 10 y entonces `ctrlc.py <pid>`.
  - **En segundo plano:** mangas de la entrega en hacienda (quedaban 1) y scotland (4) →
    `runs/night_logs/heats_entrega_28_<pista>.log`.
  - **Siguiente (~17:00):** copiar `policy.pt` → `policy_28_1700.pt`, medir las 8 pistas (oficial, seeds 1-2, salida 0;
    referencia `policy_28_0600`: 8 de 16, media 3,38) y mirar `episodes.jsonl` por pista. Si mejora: regenerar la
    entrega (comando de las 07:00) + `track_detect_test` + `stk_agent play`.
- 13:30. Revisión. DAgger vivo (it 2475, 2,54 M pasos, 60-70 sps), RAM libre 2,8 GB, VRAM 4,3 GB; `buffer_frames.meta.pt`
  se guarda con cada checkpoint (157 MB). **Mangas de la ENTREGA, hacienda: 4 de 4 victorias** (137,0 s; el mejor rival
  `op_dagger1` 153,8 s). Scotland en curso: 2 de 2 (155,6 s frente a 177-181 s).
  Primeros 25 episodios de `episodes.jsonl` (alumno en entrenamiento, con 3 rivales programados): **snowmountain 8.º y
  8.º con 3 rescates cada una** (pista floja que no estaba en la lista de 8; mirar si el profesor también falla ahí);
  minigolf 3.º; zengarden 2.º; el resto 1.º-2.º.
- 13:45. **Mangas de la ENTREGA, scotland (4): 1.º, 1.º, 4.º, 5.º** (162,8 s; primero entre los agentes en 3 de 4; desde
  las salidas 2 y 3 pierde ~13 s y `op_dagger1` le ganó una con 156,6 s). **Resumen de mangas de la entrega fuera de
  lighthouse: abyss 4 de 4, cocoa_temple 2 de 2, hacienda 4 de 4, scotland 2 de 4.** DAgger en it 2504 (93 sps sin las
  mangas), RAM libre 4,0 GB. Nada más en segundo plano hasta la medición de las ~17:00.
- 14:10. Trazas de la entrega (oficial, seed 1, salida 0; `runs/night_logs/trace_entrega_28_<pista>.log`):
  **snowmountain 8.º 158,5 s** (el 1.º 148,1 s: iba 1.º en la vuelta 2; perdió con una bomba, un yunque, un parón en
  d≈2640 y un rescate en la última curva, d≈3298) · **snowtuxpeak 6.º 136,8 s** (tres parones: d≈1477, 1716, 2885) ·
  **xr591 5.º 189,6 s** (el 1.º 174,6 s; 7 paracaídas y parones en d≈382 y 3528). Paracaídas/yunque/bomba = plátanos
  pisados: en estas pistas el alumno esquiva mal y además corre casi siempre a 23,0 m/s (sin mini-turbos). Es falta
  de datos de esas pistas (lo ataca `--adapt-tracks`); volver a trazar tras la medición de las 17:00.
- 14:35. Revisión. RAM libre 4,0 GB, VRAM 3,7 GB. **`episodes.jsonl`, 90 carreras del alumno (con 3 rivales programados),
  puesto medio por pista:** stk_enterprise 8,0 (1 carrera, 9 rescates) · olivermath 7,0 (1) · snowtuxpeak 6,8 (4; 2-4
  rescates cada una) · minigolf 6,6 (9) · snowmountain 5,9 (10; las 3 últimas con 0-1 rescates) · zengarden 4,0 (5) ·
  volcano_island 3,0 · gran_paradiso 2,6 · sandtrack 2,0 · scotland 1,5 · abyss 1,4 · cocoa_temple 1,2 · hacienda 1,1 ·
  lighthouse 1,1 · black_forest, candela_city, cornfield, ravenbridge 1,0. Sin carreras aún: xr591, fortmagma.
  **Cambio:** peso base de xr591 10 → 21 en `dagger_mix.yaml` (no le tocaba ninguna carrera). Reinicio limpio tras
  it 2630: **"buffer recuperado: 225 280 muestras"** y `steer_mae` igual que antes de parar (0,113): la persistencia
  del buffer funciona con una parada real.
- 15:35. Revisión. DAgger vivo (it 2744, 2,81 M pasos, 83 sps), RAM libre 3,9 GB. Puesto medio reciente (141 carreras):
  stk_enterprise 8,0 · olivermath 7,7 · fortmagma 7,5 · minigolf 5,8 · **snowmountain 5,9 → 4,7 · snowtuxpeak 6,8 → 4,7** ·
  zengarden 4,2 · sandtrack 2,8 · gran_paradiso 2,7 · resto 1,0-1,7.
  **OJO xr591: 0 carreras de 141 y 0 muestras de 300 000 en el buffer** (probabilidad actual 4,3 % por carrera; por azar
  saldría ~1 % de las veces). No hay aviso de pista no disponible y el sorteo replicado a mano sí la elige. Si en la
  revisión de las 16:30 sigue en 0, investigar (`sample_settings`, semillas `(4242+it)*1000+i`).
- 16:40. Revisión. DAgger vivo (it 2860, 2,93 M pasos), RAM libre 3,5 GB. xr591 ya tiene carreras (puesto 7,0): lo de
  antes era azar. Puesto medio reciente: olivermath 7,0 · xr591 7,0 · stk_enterprise 6,6 · fortmagma 5,3 · minigolf 5,2 ·
  snowtuxpeak 5,0 · snowmountain 4,2 · zengarden 4,0 · sandtrack 2,5 · resto 1,0-1,8.
  **En curso (segundo plano):** `dagger_mix/policy_28_1635.pt` (manifiesto `agent_dagger_mix_28_1635.json`), oficial,
  seeds 1-2, salida 0, en las 8 pistas de referencia + snowmountain y minigolf →
  `runs/night_logs/eval_mix_28_1635_otras.log`. Referencia `policy_28_0600` (8 pistas): 8 victorias de 16, media 3,38.
  **Si mejora claramente** (media ≤ ~2,9 y sin empeorar abyss/cocoa_temple/hacienda/black_forest): regenerar la entrega
  (comando de las 07:00 con `--policy runs/ppo_rl/dagger_mix/policy_28_1635.pt`; guardar antes la actual como
  `Proyecto/entrega_28_0600/`), `track_detect_test`, 8 oficiales en lighthouse y `stk_agent play`.
- 17:05. **Mixto `policy_28_1635` (2,93 M pasos; 3,4 h con pesos adaptativos), oficial, seeds 1-2, salida 0:**
  zengarden 6,7 · xr591 8,8 · snowtuxpeak 1,7 · scotland 1,1 · hacienda 2,1 · black_forest 1,2 · abyss 4,1 ·
  cocoa_temple 2,1 → **16 carreras: 7 victorias, media 3,31** (referencia `policy_28_0600`: 8 victorias, 3,38). Extra:
  snowmountain 5,1 · minigolf 3,8. **Sin mejora clara** (mejor en snowtuxpeak/scotland, algo peor en zengarden, abyss
  y cocoa_temple; con 2 carreras por pista es ruido) → **la entrega NO cambia.**
- **17:15. CAMBIO DE ESTRATEGIA: segundo modelo para las pistas flojas.** El mixto no sube en las flojas sin ceder en las
  fuertes (20 pistas en una red pequeña). Igual que el especialista de lighthouse, ahora se entrena **`dagger_flojas`**:
  solo fortmagma, minigolf, olivermath, snowmountain, snowtuxpeak, stk_enterprise, xr591 y zengarden
  (`configs/dagger_flojas.yaml`; parte de `dagger_mix/policy_28_1710.pt` = mixto parado limpio en it 2930, 3,00 M pasos).
  - **Corriendo:** `run_dagger.ps1 -Run dagger_flojas -Buffer 300000 -Disk -Adapt 3 -Init
    runs/ppo_rl/dagger_mix/policy_28_1710.pt` (log `runs/night_logs/dagger_flojas.log`; si muere, relanzar con ese
    mismo comando: reanuda de `dagger_flojas/last.pt` y recupera el buffer). `dagger_mix` queda PARADO (reanudable).
  - **Evaluar cada ~3-4 h** (primera ~20:30): copiar `dagger_flojas/policy.pt` → `policy_<dd>_<hhmm>.pt`, manifiesto
    como `agent_dagger_mix_28_1635.json`, oficial seeds 1-2 salida 0 en las 8 flojas. Referencia del modelo principal
    de la entrega en esas pistas (2 carreras): zengarden 4,2 · xr591 8,8 · snowtuxpeak 8,4 · snowmountain 8 (traza) ·
    minigolf ~3-8 · sin medir: fortmagma, olivermath, stk_enterprise (medirlas con `../entrega/agent.json`).
  - **Entrega:** añadir `--specialist PISTA=runs/ppo_rl/dagger_flojas/policy_X.pt` SOLO en las pistas donde gane con
    claridad al principal (≥ 4 carreras por pista y modelo antes de decidir). Antes: `track_detect_test` (la pista se
    detecta con la cabeza `track` del principal, umbral 0,8; xr591 y snowmountain salieron con p≈0,87-0,88: si no
    llega al umbral conduce el principal, sin daño), oficiales en lighthouse y `stk_agent play`.
- 17:24. Referencia de la ENTREGA en flojas sin medir (oficial, seeds 1-2, salida 0): fortmagma 8, 6 · olivermath 8, 8 ·
  stk_enterprise 8, 8 (snowmountain y minigolf no llegaron a correr).
- **17:26. TODO DETENIDO por el usuario ("para"). Revisión horaria BORRADA.** `dagger_flojas` parado limpio tras it 50
  (51 200 pasos; `last.pt` + `buffer_frames.meta.pt` 17:25). Reanudar con
  `run_dagger.ps1 -Run dagger_flojas -Buffer 300000 -Disk -Adapt 3 -Init runs/ppo_rl/dagger_mix/policy_28_1710.pt`.
  `dagger_mix` también parado y reanudable (it 2930). La entrega (`Proyecto/entrega/`) NO cambió.
- **17:45. REANUDADO por el usuario ("continua"). Revisión horaria activa (minuto :17).** `dagger_flojas` reanudado
  en it 50 ("buffer recuperado: 51 200 muestras"). En segundo plano: referencia de la entrega en snowmountain y
  minigolf → `runs/night_logs/eval_entrega_28_flojas_b.log`. Primera evaluación de `dagger_flojas` ~20:30.
- 18:00. **Referencia completa de la ENTREGA en las 8 flojas** (oficial, seeds 1-2, salida 0): fortmagma 8, 6 ·
  olivermath 8, 8 · stk_enterprise 8, 8 · snowmountain 8, 8 (166,0 / 176,2 s) · minigolf 1, 7 · zengarden 4, 2 ·
  xr591 8, 8 · snowtuxpeak 8, 4 → **16 carreras: 1 victoria, media 6,94.** Es la cifra a batir por `dagger_flojas`.
- 18:26. Revisión. `dagger_flojas` it 164 (168k pasos, 94 sps), RAM libre 4,2 GB, VRAM 3,7 GB. Puesto medio reciente en
  entrenamiento (3 rivales programados): fortmagma 6,5 · stk_enterprise 5,0 · zengarden 4,5 · xr591 3,8 ·
  snowmountain 3,7 · olivermath 3,5 · minigolf 3,0 · snowtuxpeak 1,7 (en el mixto: 4,0-7,0). Va bajando en todas.
- 19:26. Revisión. it 300 (307k pasos; buffer ya lleno, 300k), RAM 3,9 GB. Puesto medio reciente: olivermath 5,3 ·
  xr591 4,2 · fortmagma 4,2 · minigolf 3,8 · zengarden 3,8 · snowtuxpeak 3,0 · stk_enterprise 2,8 · snowmountain 2,5.
  Evaluación oficial a las ~20:30.
- 20:27. Copia `dagger_flojas/policy_28_2030.pt` (it 430, 440k pasos; manifiesto `agent_dagger_flojas_28_2030.json`).
  En curso: oficial en las 8 flojas, seeds 1-2, salida 0 → `runs/night_logs/eval_flojas_28_2030.log` (referencia de
  la entrega: 1 de 16, media 6,94). Si gana claramente: seeds 3-4 de ambos (≥ 4 carreras por pista) antes de decidir.
- 21:20. **`dagger_flojas/policy_28_2030` (440k pasos), oficial seeds 1-2, salida 0: 4 victorias de 16, media 4,62**
  (entrega 1 de 16, 6,94). Por pista (flojas → entrega): fortmagma 5,8 → 8,6 · olivermath 6,8 → 8,8 (72/82 s frente a
  83/83 s) · stk_enterprise 6,7 → 8,8 (210/205 frente a 224/235 s) · snowmountain 1,5 → 8,8 (142/154 frente a
  166/176 s) · minigolf 5,1 → 1,7 · **zengarden 6,4 → 4,2 (peor)** · xr591 7,3 → 8,8 · snowtuxpeak 1,1 → 8,4
  (131/120 frente a 140/137 s). En curso: seeds 3-4 de los dos modelos en paralelo (`eval_flojas_28_2030_b.log`,
  `eval_entrega_28_flojas_c.log`). Decidir con 4 carreras por pista y modelo.
- 20:55. `make_entrega` acepta `--specialist PISTA1,PISTA2,...=modelo.pt` (una sola copia del fichero) y `agent.py`
  carga una vez cada fichero aunque sirva a varias pistas. Probado en una carpeta de prueba (scratchpad): 4 pistas → 3
  ficheros, el mismo objeto para las 3 flojas. La entrega real NO se tocó todavía.
- 20:57. El usuario pidió parar ("paralo por ahora") y a los 2 min "continua". Se perdió la iteración 470-479 (el
  Ctrl+C llegó fuera de un checkpoint). 21:00: `dagger_flojas` reanudado en it 470 ("buffer recuperado: 300 000
  muestras"); seeds 3-4 de los dos modelos relanzadas desde cero; revisión horaria activa otra vez.
- 21:25. `dagger_flojas/policy_28_2030`, seeds 3-4: fortmagma 7, 8 · olivermath 8, 8 · stk_enterprise 8, 8 ·
  snowmountain 1, 1 · minigolf 6, 7 · zengarden 5, 1 · xr591 4, 2 · snowtuxpeak 8, 1 → 4 de 16, media 5,19.
  **Con seeds 1-4 (4 carreras por pista):** fortmagma 7,0 · olivermath 7,5 · stk_enterprise 7,25 · snowmountain 2,0 ·
  minigolf 4,75 · zengarden 4,0 · xr591 4,0 · snowtuxpeak 2,75 → 8 de 32, media 4,91. La entrega en seeds 3-4 falló al
  lanzar (variable de shell perdida en el `&`); relanzada sola → `eval_entrega_28_flojas_c.log`.
- 21:36. Revisión. `dagger_flojas` it 529 (542k pasos), RAM libre 1,6 GB (DAgger + una evaluación; no hay programas
  del usuario abiertos). Puesto medio reciente: fortmagma 6,0 · olivermath 4,7 · xr591 3,8 · zengarden 3,8 ·
  stk_enterprise 2,8 · minigolf 2,5 · snowtuxpeak 2,0 · snowmountain 1,2. Entrega seeds 3-4 a medias (8 de 16).
- 21:45. **Comparación con 4 carreras por pista (oficial, seeds 1-4, salida 0), entrega → `dagger_flojas/policy_28_2030`:**

  | pista | entrega (puestos) | media | flojas (puestos) | media | tiempo medio |
  |---|---|---|---|---|---|
  | snowmountain | 8 8 5 8 | 7,25 | 1 5 1 1 | **2,0** | 166 → 147 s |
  | snowtuxpeak | 8 4 7 8 | 6,75 | 1 1 8 1 | **2,75** | 140 → 129 s |
  | xr591 | 8 8 8 8 | 8,0 | 7 3 4 2 | **4,0** | 198 → 186 s |
  | zengarden | 4 2 8 8 | 5,5 | 6 4 5 1 | **4,0** | 107 → 103 s |
  | minigolf | 1 7 8 6 | 5,5 | 5 1 6 7 | **4,75** | 227 (una de 544 s) → 117 s |
  | stk_enterprise | 8 8 8 8 | 8,0 | 6 7 8 8 | **7,25** | 244 → 221 s |
  | fortmagma | 8 6 8 8 | 7,5 | 5 8 7 8 | **7,0** | 180 → 161 s |
  | olivermath | 8 8 8 1 | 6,25 | 6 8 8 8 | 7,5 | 76 → 75 s |
  | **total** | 2 de 32 | 7,06 | 8 de 32 | **4,91** | |

  **Decisión:** el modelo de flojas pasa a especialista en las 7 primeras (mejor puesto y tiempo); olivermath sigue con
  el principal (peor puesto). Candidata en `Proyecto/entrega_tres/` (principal y lighthouse idénticos byte a byte a la
  entrega actual; un único fichero `policy_especialista2.pt` para las 7 pistas; 21,6 MB). En curso: `track_detect_test`
  (`runs/night_logs/detect_entrega_tres.log`). Después: lighthouse 4 oficiales + abyss/hacienda (debe decir "modelo:
  principal") + snowmountain/xr591 ("especialista") y `stk_agent play`. Si pasa: `entrega` → `entrega_28_dos_modelos`
  y `entrega_tres` → `entrega`.
- 22:05. `track_detect_test ../entrega_tres/agent.json --seeds 1 2`: **160 de 160 correctas, 0 dudosas, 0 equivocadas,
  ningún falso "lighthouse"**; "modelo: especialista" exactamente en lighthouse + las 7 flojas (8 de 8 salidas cada una).
  En curso: carreras de validación (`eval_entrega_tres_lh.log`: lighthouse seeds 42 1 2 3; `eval_entrega_tres_otras.log`:
  abyss, hacienda, snowmountain, xr591 seed 5).
- **22:35. ENTREGA NUEVA: `Proyecto/entrega/` = TRES MODELOS** (principal `dagger_mix/policy_28_0600.pt` + lighthouse
  `dagger_lh/policy_27_0155.pt` + flojas `dagger_flojas/policy_28_2030.pt` en snowmountain, snowtuxpeak, xr591,
  zengarden, minigolf, stk_enterprise y fortmagma; CPU, `use_stall`; 21,6 MB). Validación: lighthouse 4 de 4 (102-107 s);
  abyss 3.º y hacienda 6.º con "modelo: principal" (mismo modelo que antes: una carrera, ruido); snowmountain 3.º y
  xr591 8.º con "modelo: especialista"; **`stk-agent play` desde fuera del repo: 1.º en 94,4 s, 3,5 ms por llamada.**
  La anterior (dos modelos) queda en `Proyecto/entrega_28_dos_modelos/`; la candidata sigue en `Proyecto/entrega_tres/`.
  **Para regenerarla** (p. ej. con un `dagger_flojas` mejor):
  `python -m ppo_rl.make_entrega --policy runs/ppo_rl/dagger_mix/policy_28_0600.pt --specialist
  lighthouse=runs/ppo_rl/dagger_lh/policy_27_0155.pt --specialist
  snowmountain,snowtuxpeak,xr591,zengarden,minigolf,stk_enterprise,fortmagma=<flojas.pt> --out ../entrega_X --name
  tux_dagger --device cpu --use-stall`, validar (`track_detect_test`, oficiales, `stk-agent play`) y entonces cambiar.
- **Siguiente (~00:30):** copia nueva de `dagger_flojas` y medirla en las 8 flojas, seeds 1-4, frente a
  `policy_28_2030` (4,91). Si mejora, regenerar la entrega con ese fichero y revalidar.
- 22:36. Revisión. `dagger_flojas` it 643 (658k pasos), RAM 3,9 GB. Puesto medio reciente: fortmagma 7,7 ·
  stk_enterprise 5,2 · zengarden 4,5 · minigolf 4,2 · xr591 4,0 · olivermath 2,5 · snowmountain 2,3 · snowtuxpeak 1,5.
  fortmagma no mejora: ¿es el profesor? En curso: `teacher_eval` (8 karts, 3 vueltas, 3 rivales, `--tracker`, seeds
  1-4, 2 workers) en fortmagma, stk_enterprise, olivermath → `runs/night_logs/teacher_flojas3.log`. Si el profesor
  también queda atrás en fortmagma: afinarlo para esa pista (`--tune-track fortmagma`, validar con `pertrack_validate`).
- 22:45. **Profesor en esas pistas** (12 carreras, 3 rivales): fortmagma 148,9 s, puesto 2,0, gana 50 %, +5,1 s sobre el
  mejor bot · olivermath 65,4 s, puesto 4,25, 50 % · stk_enterprise 189,7 s, puesto 2,5, 50 %. El profesor gana solo la
  mitad: es el techo del alumno (que va ~10 s más lento: fortmagma 156-168 s).
  **En curso:** afinado ES del profesor por pista (20 gen × 6, 4 carreras por candidato) en fortmagma → stk_enterprise
  → olivermath, encadenado en `runs/night_logs/teacher_tune_flojas.json` (NO en `teacher_params.json`: el DAgger
  recarga ese fichero al cambiar). Logs `teacher_tune_<pista>.log`. Después: validar cada pista con seeds nuevas
  (p. ej. 61-66 × salidas 0-3, frente a `teacher_params.json`) y pasar solo las que mejoren (copia de seguridad antes);
  el DAgger de flojas las recogerá solo.
- 23:36. Revisión. `dagger_flojas` it 757 (775k pasos), RAM 3,5 GB. Puesto medio reciente: fortmagma 4,8 · olivermath
  4,0 · stk_enterprise 3,7 · minigolf 3,0 · xr591 3,0 · snowmountain 2,5 · zengarden 2,0 · snowtuxpeak 1,5 (todas
  mejor que a las 22:36). Afinado del profesor (puntuación = tiempo medio + castigo por rescates, 4 carreras):
  fortmagma 146,3 → 138,5 s (terminado; optimista por selección, hay que validar) · stk_enterprise 187,3 → 171,3 s
  (gen 10 de 20) · olivermath pendiente.
- **29-nov 00:16. TODO DETENIDO por el usuario ("paralo"). Revisión horaria BORRADA.**
  - `dagger_flojas` parado limpio tras it 830 (850k pasos; `last.pt` + `buffer_frames.meta.pt` 00:15). Reanudar:
    `run_dagger.ps1 -Run dagger_flojas -Buffer 300000 -Disk -Adapt 3 -Init runs/ppo_rl/dagger_mix/policy_28_1710.pt`.
  - Afinado del profesor: fortmagma (146,3 → 138,5 s) y stk_enterprise (187,3 → 171,3 s) TERMINADOS y guardados en
    `runs/night_logs/teacher_tune_flojas.json`; olivermath quedó sin empezar. **Falta validarlos** (seeds nuevas,
    frente a `teacher_params.json`) antes de copiarlos a `teacher_params.json`.
  - La ENTREGA vigente es la de tres modelos de las 22:35 (validada). Nada a medias que la afecte.
- **29-nov 00:40 PLAN FINAL. El usuario: "continua; se presenta en 24 h" (≈ 30-nov 00:30).** `dagger_flojas` reanudado
  en it 830 (buffer 300 000 recuperado). Revisión horaria activa (minuto :17). Hitos:
  1. **~01:15** validación del profesor afinado (fortmagma, stk_enterprise; seeds 61-66 × salidas 0-3 = 24 carreras por
     pista y versión → `runs/night_logs/teacher_val_{actual,nuevo}.log`). Si mejora el tiempo medio y no empeora puesto
     ni rescates en una pista: copiar SOLO el ajuste de esa pista a `teacher_params.json` (copia previa
     `teacher_params_antes_tune_29nov.json`); el DAgger lo recarga solo.
  2. **~04:00** copia `dagger_flojas/policy_29_0400.pt`, oficial en las 8 flojas seeds 1-4 frente a `policy_28_2030`
     (8 de 32, media 4,91). Si mejora (media ≤ ~4,5, sin hundirse en ninguna pista): candidata `entrega_cuatro`
     (comando de las 22:35 con el fichero nuevo), `track_detect_test`, lighthouse 4 oficiales, `stk-agent play`, y
     cambiar (guardar la actual como `entrega_28_tres_modelos`).
  3. **~10:00** repetir el paso 2 si el usuario no ha parado.
  - **01:20. Validación del profesor afinado: DESCARTADO.** 24 carreras por pista (seeds 61-66 × salidas 0-3, 3 rivales):
    fortmagma actual 148,9 s / puesto 2,42 / gana 50 % → afinado 149,8 s / 2,54 / 54 % · stk_enterprise actual 181,6 s /
    1,38 / 79 % → afinado 187,6 s / 1,79 / 62 %. Las mejoras del afinado (138,5 y 171,3 s) eran suerte de selección con
    4 carreras por candidato. `teacher_params.json` NO cambia. (Lección: para afinar con rivales hacen falta ≥ 12
    carreras por candidato; no hay tiempo antes de la entrega.)
  1b. **Prueba de "rivales tan buenos como nosotros"** (en cola tras la validación del profesor): mangas en lighthouse,
     seeds 1-2 (8 mangas), la entrega contra `dagger_lh_28_0305`, `dagger_lh_27_0155` (= nuestro especialista: espejo)
     y `dagger_mix_28_1635` → `runs/night_logs/heats_fuertes_lighthouse.log`. Mide cuánto gana o pierde cuando los
     otros agentes son igual de rápidos (más choques, más ítems). Si pierde mucho: ver con `hit_stats`/`trace_heat`.
  - **01:45. Mangas contra rivales tan buenos como nosotros** (lighthouse, seeds 1-2, 8 mangas): **la entrega gana 5 de
    8** (puesto medio 2,75; primera entre agentes 1,88; 104,5 s) · `dagger_lh_28_0305` 2 de 8 (105,3 s) ·
    `dagger_lh_27_0155` 0 (107,2 s; es el mismo modelo que nuestro especialista: ruido/dispositivo) ·
    `dagger_mix_28_1635` 1 (108,5 s). Seed 1: 4 de 4. **Seed 2: 6.º (112,7 s), 7.º (117,5 s) y 4.º (112,4 s)** — con
    rivales rápidos hay más choques e ítems. En curso: `trace_heat` de seed 2 rot 1 y rot 2
    (`runs/night_logs/trace_fuertes_s2_rot{1,2}.log`) para ver qué le frena.
  - 02:10. Repetidas con traza, las mismas dos mangas salen distintas (no deterministas): **2.º en 108,8 s y 2.º en
    100,5 s** (esta última empatada al centésimo con el 1.º). Lo que le frena: un frenazo con un bot al inicio y, ya
    líder o 2.º, **yunque + 2 paracaídas** (ítems que el juego da a los rivales de atrás contra el que va delante) y
    salidas de pista leves en curvas. No hay un fallo concreto que corregir: es el precio de ir delante con rivales
    cerca. No se cambia nada.
  - 01:37. Revisión. `dagger_flojas` it 927 (949k pasos), RAM 4,4 GB. Puesto medio reciente: fortmagma 5,2 · minigolf
    4,7 · xr591 4,3 · snowtuxpeak 3,3 · zengarden 3,2 · snowmountain 3,0 · stk_enterprise 3,0 · olivermath 1,7.
    Siguiente hito: ~04:00 copia + medición.
  - 02:40. Hito 2 adelantado: copia `dagger_flojas/policy_29_0240.pt` (it 1060, 1,09 M pasos; manifiesto
    `agent_dagger_flojas_29_0240.json`). En curso: oficial en las 8 flojas, seeds 1-4, salida 0 →
    `runs/night_logs/eval_flojas_29_0240.log`. Referencia `policy_28_2030` (la de la entrega): 8 de 32, media 4,91.
  - **03:30. `policy_29_0240` (1,09 M pasos), seeds 1-4: 10 de 32, media 4,06** (28_2030: 8 de 32, 4,91). Por pista
    (29_0240 / 28_2030, puesto medio y tiempo medio): olivermath **2,0 / 7,5 (63,5 / 75 s)** · snowtuxpeak 1,5 / 2,75
    (126 / 129 s) · minigolf 2,75 / 4,75 (113 / 117 s) · stk_enterprise 5,5 / 7,25 (208 / 221 s) · snowmountain 3,5 /
    2,0 (148 / 147 s) · xr591 4,5 / 4,0 (185 / 186 s) · zengarden 5,25 / 4,0 (102 / 103 s) · fortmagma 7,5 / 7,0
    (161 / 161 s). Donde el puesto empeora el tiempo es igual (ruido de puesto); donde mejora, también baja el tiempo.
    **Decisión: un solo fichero `policy_29_0240` para las 8 flojas, ahora también olivermath** (el principal allí: 6,25).
    Candidata `Proyecto/entrega_cuatro/` (principal y lighthouse idénticos byte a byte). En curso: `track_detect_test`,
    lighthouse 4 oficiales, olivermath + abyss (enrutado), `stk-agent play`. Si pasa: `entrega` →
    `entrega_28_tres_modelos`, `entrega_cuatro` → `entrega`.
  - **03:55. ENTREGA ACTUALIZADA: `Proyecto/entrega/` = `entrega_cuatro`** (principal `dagger_mix/policy_28_0600` +
    lighthouse `dagger_lh/policy_27_0155` + flojas `dagger_flojas/policy_29_0240` en 8 pistas, ahora con olivermath;
    CPU, `use_stall`, 21,6 MB). Validación: `track_detect_test` 159 de 160 correctas, 1 dudosa (zengarden p = 0,77 →
    conduce el principal, sin riesgo), 0 equivocadas; lighthouse 4 de 4 (97-102 s); olivermath 1.º ("especialista") y
    abyss 1.º ("principal"); **`stk-agent play` 1.º en 99,7 s, 3,4 ms/llamada**. La anterior queda en
    `Proyecto/entrega_28_tres_modelos/`.
  - Siguiente: ~07:30 otra copia de `dagger_flojas` y medición seeds 1-4 frente a `policy_29_0240` (10 de 32, 4,06).
    Última oportunidad de cambio antes de la congelación de las 18:00.
  - 04:37. Revisión. `dagger_flojas` it 1278 (1,31 M pasos), RAM 4,2 GB. En curso: mangas de la entrega nueva contra
    bc/ppo1/dagger1 en snowmountain y xr591 (seed 1, 4 rotaciones) → `runs/night_logs/heats_entrega_29_<pista>.log`.
  - 05:37. Revisión. it 1379 (1,41 M pasos), RAM 3,5 GB. Puesto medio reciente: fortmagma 5,0 · minigolf 3,0 · xr591
    2,8 · stk_enterprise 2,7 · zengarden 2,5 · olivermath 2,2 · snowmountain 2,0 · snowtuxpeak 1,3. Mangas en
    snowmountain: 1.º, 1.º, 1.º en las 3 primeras (135-146 s; `op_dagger1` 140-178 s).
  - 06:37. **Mangas de la entrega nueva: snowmountain 4 de 4 victorias** (141,1 s; `op_dagger1` 162,5 s) · **xr591
    (3 de 4 hechas): 5.º, 2.º, 4.º, primera entre los agentes las 3 veces** (188-210 s; `op_dagger1` 213-276 s o no
    termina; ppo1 y bc no terminan). DAgger it 1478 (1,51 M pasos), RAM 3,3 GB. Siguiente: ~07:30 copia y medición.
    Cuarta manga de xr591: 1.º (172,1 s) → xr591 primera entre agentes 4 de 4.
  - 07:40. Hito 3: copia `dagger_flojas/policy_29_0740.pt` (it 1600, 1,64 M pasos; `agent_dagger_flojas_29_0740.json`).
    En curso: oficial 8 flojas, seeds 1-4 → `runs/night_logs/eval_flojas_29_0740.log`. Referencia (la de la entrega,
    `policy_29_0240`): 10 de 32, media 4,06. Cambiar solo si mejora claramente (media ≤ ~3,7), con la validación completa.
  - **08:40. `policy_29_0740` (1,64 M pasos): 6 de 32, media 4,66 → PEOR; la entrega NO cambia.** Por pista (0740 /
    0240): fortmagma 8,0 / 7,5 · olivermath 3,25 / 2,0 · stk_enterprise 6,75 / 5,5 · snowmountain 2,5 / 3,5 · minigolf
    3,25 / 2,75 · zengarden 3,25 / 5,25 · xr591 3,75 / 4,5 · **snowtuxpeak 6,5 / 1,5** (139-146 s frente a 120-132 s).
    Más entrenamiento ya no mejora de forma fiable (oscila ±0,6 de media entre copias). Último intento: ~12:30 otra
    copia y misma medición; después, parar el entrenamiento y dejar la entrega congelada.
  - **08:45. Cambio a PULIDO.** `dagger_flojas` parado limpio en it 1710 (1,75 M pasos; reanudable). Corriendo ahora:
    **`dagger_flojas_pulido`** (`configs/dagger_flojas_pulido.yaml`, mismas pistas) desde `dagger_flojas/policy_29_0240.pt`
    (la de la entrega) con **lr 1e-4** (antes 3e-4): `run_dagger.ps1 -Run dagger_flojas_pulido -Buffer 300000 -Disk
    -Adapt 3 -Lr 0.0001 -Init runs/ppo_rl/dagger_flojas/policy_29_0240.pt` (nuevo parámetro `-Lr`; log
    `runs/night_logs/dagger_flojas_pulido.log`; si muere, relanzar con ese comando). Idea: con lr 3e-4 las copias
    oscilan ±0,6 de puesto medio; con lr menor deberían cambiar menos y mejorar despacio.
    **~12:45:** copia `dagger_flojas_pulido/policy_29_1245.pt`, oficial 8 flojas seeds 1-4 frente a 4,06. Si ≤ ~3,7:
    candidata + validación completa y cambio antes de las 18:00. Si no: parar todo y congelar.
  - 09:31. Revisión. Pulido it 177 (181k pasos, ~100 sps), RAM 4,0 GB. Puesto medio reciente: fortmagma 6,3 · minigolf
    4,7 · zengarden 3,8 · snowtuxpeak 3,0 · snowmountain 3,0 · xr591 2,7 · stk_enterprise 2,2 · olivermath 1,5.
  - 10:31. Pulido it 329 (337k pasos), RAM 3,8 GB. Puesto medio reciente: fortmagma 5,3 · minigolf 3,5 · olivermath 3,2 ·
    xr591 2,3 · zengarden 2,2 · snowmountain 2,2 · stk_enterprise 2,2 · snowtuxpeak 2,0 (mejor que el run anterior a la
    misma hora: 4,8-1,5 con fortmagma peor).
  - 11:35. Medición adelantada (para dejar margen antes de las 18:00): copia `dagger_flojas_pulido/policy_29_1135.pt`
    (it 470, 481k pasos; `agent_dagger_flojas_pulido_29_1135.json`), oficial 8 flojas seeds 1-4 →
    `runs/night_logs/eval_pulido_29_1135.log`. Referencia (entrega): 10 de 32, media 4,06. Si no mejora, una última
    copia ~14:00.
  - **12:35. Pulido `policy_29_1135`: 11 de 32, media 3,75** (entrega 0240: 10 de 32, 4,06) → diferencia dentro del
    ruido: NO se cambia entero. Por pista (pulido / 0240, puesto; tiempo medio): fortmagma 6,25 / 7,5 (158 / 161 s) ·
    olivermath 3,0 / 2,0 · stk_enterprise 7,25 / 5,5 (208 / 208 s) · snowmountain 4,25 / 3,5 (153 / 148 s) · minigolf
    3,5 / 2,75 · **zengarden 1,25 / 5,25 (98 / 102 s; medianas 97,7 / 106,7 s)** · xr591 3,5 / 4,5 (183 / 185 s) ·
    snowtuxpeak 1,0 / 1,5 (124 / 126 s). Zengarden es la única diferencia clara → confirmando con seeds 5-8 de los dos
    (`eval_pulido_zen.log`, `eval_0240_zen.log`). Si se confirma: pulido como especialista SOLO en zengarden
    (`--specialist zengarden=runs/ppo_rl/dagger_flojas_pulido/policy_29_1135.pt`, el resto igual), validación completa
    y cambio antes de las 18:00.
  - **12:27. NO se confirma:** zengarden seeds 5-8: pulido 8, 1, 6, 8 · entrega 7, 8, 2, 2 (8 carreras en total: 3,5 /
    5,0, 100 / 102,5 s: ventaja pequeña y ruidosa). **La entrega no cambia.**
  - **12:30. ENTREGA CONGELADA Y TODO PARADO (antes de las 18:00 previstas).** Motivo: las copias nuevas oscilan dentro
    del ruido (±0,6 de puesto medio con 32 carreras); elegir entre ellas sería elegir por suerte. Revisión horaria
    borrada. `dagger_flojas_pulido` parado limpio en it 580 (594k pasos); `dagger_flojas` en it 1710; `dagger_mix` en
    it 2930 (todos reanudables). LEEME de la entrega corregido (nombre de carpeta y modelos).
  - **ENTREGA FINAL = `Proyecto/entrega/`** (= `entrega_cuatro`): principal `dagger_mix/policy_28_0600` + lighthouse
    `dagger_lh/policy_27_0155` + flojas `dagger_flojas/policy_29_0240` (8 pistas). CPU, `use_stall`, 21,6 MB.
    Copias anteriores: `entrega_28_tres_modelos/`, `entrega_28_dos_modelos/`, `entrega_solo_lighthouse/`.
  - **13:00. Nombre del agente: "Deep Prompting"** (pedido del usuario). Probado con `stk-agent play` (1.º, 96,5 s) y
    `stk-agent league`.
  - **13:05. FALLO ENCONTRADO en la liga OFICIAL (`stk-agent league`, agentes en procesos aparte):** en lighthouse la
    detección dio "?" (p = 0,75 y 0,77) → condujo el principal (125 y 116 s en vez de ~100). Traza: las 7 primeras
    decisiones lighthouse 1,00; luego el otro agente, pegado delante en la salida, tapa la vista y la red ve
    cocoa_temple con 0,97-1,00 → la media de la ventana FIJA de las 15 primeras decisiones queda en 0,58. Nuestras
    mangas simuladas (`heat_eval`) nunca lo mostraron (p = 0,99-1,00).
    **Arreglo en `ppo_rl/agent.py`:** ventana DESLIZANTE de 15 decisiones; decide en cuanto una pista pasa de 0,8; si
    en 300 decisiones (20 s) no, conduce el principal. `track_detect_test` adaptado (hasta 25 s).
  - **Validado e instalado:** `track_detect_test` 160/160 (0 dudosas, 0 equivocadas). Liga oficial 4 agentes (vs op_bc,
    op_ppo1, op_dagger1; seed 1, 4 rotaciones): lighthouse 1-1-1-1 (97-103 s, especialista en las 4), snowmountain
    1-6-6-1 (especialista en las 4; los 6º son de conducción con tráfico, no de detección), abyss 1-1-2-1 (principal).
    `Proyecto/entrega` = `entrega_cinco` (nombre "Deep Prompting"); la anterior queda en `entrega_29_ventana_fija`.
    Candidata `Proyecto/entrega_cinco/` (mismos pesos y config byte a byte; solo cambia `agent.py` y el nombre).
    En curso: liga oficial con 4 agentes (con bc/ppo1/dagger1) en lighthouse, snowmountain y abyss, seed 1;
    `track_detect_test` en las 20 pistas. Si pasa: `entrega` → `entrega_29_ventana_fija`, `entrega_cinco` → `entrega`.
  4. **29-nov 18:00 CONGELACIÓN: a partir de aquí NO se toca `Proyecto/entrega/`.** Solo verificaciones (mangas,
     `stk-agent play`) y dejar el entrenamiento parado limpio.
- 07:10. (historial) mangas de la ENTREGA (dos modelos) contra bc/ppo1/dagger1 en abyss, cocoa_temple, hacienda y scotland (4 por pista; `runs/night_logs/heats_entrega_28_<pista>.log`). Es la medida que cuenta en la liga fuera de lighthouse (puesto entre agentes).
- **Sigue corriendo:** mixto `dagger_mix` (2,2 M pasos). **Pendientes:** (1) seguir entrenándolo y volver a medir las 8
  pistas cada ~4 h (referencia: 8 de 16, media 3,38); regenerar la entrega si mejora; (2) mirar la carrera mala de
  abyss (238 s) con `trace_race` si se repite; (3) xr591 y snowtuxpeak siguen mal (subirles peso si sobra tiempo);
  (4) preguntas al usuario: pistas de la liga; PyTorch en la máquina del profesor; nombre del agente/grupo para
  `agent.json` (ahora "tux_dagger").

### Sesión del 27-nov (lo más reciente; leer primero)

**Pedido del usuario (26-nov noche):** seguir entrenando toda la noche; que sea el mejor agente y gane a todos;
recordar que puede lanzar ítems hacia atrás para bloquear. Sigue sin saberse en qué pistas será la liga.

**Estado 27-nov 00:30**

- **Entrega vigente:** `Proyecto/entrega/` = especialista `dagger_lh/policy_0520.pt` (CPU, `use_stall`): lighthouse 14 de 16
  oficiales (media 1,38), 10 de 12 mangas (media 1,42, 102,6 s).
- **Corriendo:** especialista `dagger_lh` reanudado 00:02 desde it 390 (399k pasos) en ventana visible
  (`run_dagger.ps1 -Run dagger_lh`; log `runs/night_logs/dagger_lh.log`).
- **Horario de la noche:**
  1. Especialista hasta ~03:30. Entonces: parar tras una iteración múltiplo de 10 (`python ppo_rl/ctrlc.py <pid del python
     base>`), copiar `policy.pt` → `policy_27_0330.pt`, y lanzar el mixto: `run_dagger.ps1 -Run dagger_mix` (reanuda en it
     770, 790k pasos; `track_weights` por uso de la clase, lighthouse 10 %).
  2. Con el mixto ya corriendo, evaluar el especialista nuevo: `official_eval` lighthouse seeds 8-23 y
     `analysis/heat_eval` contra bc/ppo1/dagger1 (seeds 1 2 3) con manifiesto `use_stall: true`. Referencias de
     `policy_0520`: 14 de 16 (1,38) y 10 de 12 (1,42). Si es mejor o igual con ≥ 26 de 28 victorias sumadas o media
     menor, pasa a ser el especialista de la entrega.
  3. Por la mañana (~08:30): medir el mixto fuera de lighthouse (official_eval zengarden xr591 snowtuxpeak scotland
     hacienda black_forest abyss cocoa_temple, seeds 1 2, salida 0; referencia `policy_0805`: 7,4 · 7,7 · 8,8 · 7,1 · 1,8 ·
     1,3) y decidir si la entrega pasa a dos modelos (`make_entrega --policy <mixto> --specialist lighthouse=<esp>
     --device cpu --use-stall`), repitiendo antes `analysis/track_detect_test.py`.
- **Ítems hacia atrás (medido 00:20, lighthouse, 72 mangas con 3 rivales por modo):** solo adelante 100,9 s / 1,22 /
  86 % · atrás apuntando con el estado 100,8 s / 1,35 / 85 % · **atrás "a ciegas" (`items_mode=3`, nuevo) 100,3 s /
  1,18 / 88 %**. Para el profesor actual (se escapa pronto) lanzar hacia atrás casi no cambia el resultado, pero el modo
  a ciegas no es peor y es el único que la red de píxeles puede imitar (no ve detrás): suelta chicle y lanza bolos/
  tartas/desatascador hacia atrás en cuanto no hay blanco delante, salvo que vaya último. En curso: la misma
  comparación en zengarden/scotland/hacienda/abyss (144 mangas por modo). Si el modo 3 no es peor, ponerlo en
  `teacher_params.json` (`"items_mode": 3.0`; el DAgger debe REINICIARSE para cargar el código nuevo del profesor).

- 00:45. Ítems, otras pistas (zengarden/scotland/hacienda/abyss, 144 mangas por modo): solo adelante 127,2 s / 1,28 /
  87 % · atrás apuntando 128,4 s / 1,44 / 83 % · atrás a ciegas 128,1 s / 1,35 / 85 %. Sumando lighthouse (216 mangas
  por modo): los tres iguales dentro del ruido. **Decisión: `items_mode = 3` (a ciegas)** en `teacher_params.json`
  (general y los 17 ajustes por pista; copia anterior `teacher_params_items2_27nov.json`): no es peor, libera el hueco
  del ítem y la red puede imitarlo. DAgger especialista reiniciado 00:33 (it 480) con ese profesor.
- El log del DAgger guarda ahora en `metrics.jsonl` `dagger/fire_rec` (de los disparos del profesor, cuántos hace la red),
  `dagger/back_rec` (ídem hacia atrás) y `dagger/fire_extra` (dispara teniendo ítem cuando el profesor espera). Mirarlos
  en la próxima revisión: si `back_rec` < 0,5 tras 2 h, subir el peso de `look_back` en `bin_w`.

- 00:54. Especialista it 561 (574k pasos), 107 pasos/s, sin errores. Con el profesor de ítems a ciegas el alumno copia
  casi todo: `fire_rec` 0,99, `back_rec` 0,99, `fire_extra` 0,006 (no hace falta tocar pesos). En sus mangas de
  entrenamiento: puesto medio 1,3-1,5, rescates ~0.
- 00:56. En segundo plano (3 procesos): afinado por pista de las 3 que faltaban (ravenbridge_mansion, volcano_island,
  black_forest), partiendo de `teacher_params.json` (ítems a ciegas); tras cada una se copia a `teacher_params.json`.

- 02:16. **Especialista `dagger_lh/policy_27_0155.pt` (771k pasos): oficial lighthouse 16 seeds → 15 victorias, puesto
  medio 1,06, peor carrera 2.º (114,1 s); victorias en 96-115 s.** Mejor que `policy_0520` (14 de 16; 1,38). En curso:
  sus 12 mangas (`runs/night_logs/heats_lh_27_0155.log`; manifiesto `agent_dagger_lh_27_0155.json`). Si ≥ 10 de 12,
  regenerar `../entrega` con él:
  `python -m ppo_rl.make_entrega --policy runs/ppo_rl/dagger_lh/policy_27_0155.pt --out ../entrega --name tux_dagger
  --device cpu --use-stall --force` y probar con `stk_agent play` (ver comando en el historial del 26-nov).
- **Horario corregido:** como el especialista sigue mejorando, dejarlo hasta ~04:30 (≈ 1,2 M pasos); entonces parar,
  guardar `policy_27_0430.pt`, lanzar el mixto (`run_dagger.ps1 -Run dagger_mix`) y evaluar ese último especialista
  (16 oficiales + 12 mangas) para elegir entre 27_0155 y 27_0430.

- 03:25. **ENTREGA ACTUALIZADA: `Proyecto/entrega/` = especialista `dagger_lh/policy_27_0155.pt`** (771k pasos; CPU,
  `use_stall`). Lighthouse: 15 de 16 oficiales (media 1,06) + 11 de 12 mangas (media 1,08, 100,6 s, siempre el mejor de
  los agentes) = 26 de 28. `stk_agent play`: 1.º en 97,4 s, 3,8 ms por llamada. La entrega anterior (0520) quedó en
  `Proyecto/entrega_anterior_0520/`. Referencias a batir ahora: 15 de 16 y 11 de 12.

- 04:00. **Cambio de entrenamiento hecho.** Especialista parado en it 1100 (1,13 M pasos; `dagger_lh/last.pt` 03:57,
  copia `policy_27_0355.pt`, manifiesto `agent_dagger_lh_27_0355.json`). **Corriendo ahora: mixto `dagger_mix`** (reanudado
  en it 770; log `runs/night_logs/dagger_mix.log`; profesor con ítems a ciegas y afinado por pista en 19 de 20).
  En curso (segundo plano): evaluación de `policy_27_0355` (16 oficiales + 12 mangas →
  `runs/night_logs/eval_lh_27_0355_lh16.log`, `heats_lh_27_0355.log`). **Regla:** solo sustituye a `policy_27_0155` en la
  entrega si suma más victorias que 26 de 28 o iguala con mejor puesto medio (1,06 / 1,08).
  También sigue el afinado de black_forest (última pista).
- **Para la mañana (~09:00):** medir el mixto fuera de lighthouse (ver horario arriba, punto 3) con su `policy.pt` copiado.

- 05:18. **Profesor cerrado en las 20 pistas.** Validación (`analysis/pertrack_validate.py`, 24 mangas con 3 rivales por
  variante; log `analysis/out/pertrack_validate.log`): se quedan con ajuste propio hacienda (132,5 s frente a 143,9),
  candela_city (123,3 / 129,3), abyss (146,5 / 153,1), cornfield_crossing (146,9 / 157,5), gran_paradiso_island
  (161,2 / 166,7), ravenbridge_mansion (153,0 / 154,2), volcano_island (232,2 / 242,8), black_forest (322,5 / 356,0);
  vuelven a parámetros generales cocoa_temple (185,7 frente a 153,0) y snowmountain (139,9 / 136,7).
  `teacher_params.json` tiene ajuste propio en 18 pistas; en estas 10 el profesor gana el 83-100 % de las mangas.
  El DAgger mixto lo recarga solo. No queda afinado pendiente.
- 04:54 y 05:22. Especialista `policy_27_0355` (1,13 M pasos): oficial 12 de 16 (media 1,62); mangas 11 de 12 (media 1,08, 101,2 s) → 23 de 28. NO supera a `policy_27_0155` (26 de 28): la entrega no cambia.
  Las versiones del especialista desde 391k pasos rinden ~85 % ± ruido; con 28 carreras no se distinguen. La entrega
  sigue con `policy_27_0155` (26 de 28) salvo que 27_0355 lo supere en el total.

- 05:45. **Dónde pierde el alumno en lighthouse** (18 carreras trazadas del modelo de la entrega con
  `analysis/trace_heat.py`, que ahora anota el metro de pista de cada frenazo; logs `runs/night_logs/trazas*_27_0155.log`):
  16 victorias de 18; ~1,9 frenazos en seco por carrera (el profesor: 0,9). De 31 frenazos localizados, 7 en los metros
  100-125 y 7 en 150-211 (otros grupos: 300-350, 387-406, 505-554). En la carrera mala (8.º, 132,7 s) rebotó tres veces
  contra algo en el metro 124. El profesor afinado traza muy justo (9 % fuera de pista) y el alumno a veces toca.
- 06:00. `teacher_eval --noise σ` (con `--tracker`): temblor de volante AR(1) como el error del alumno. Profesor de
  lighthouse, 48 mangas: σ = 0 → 101,8 s, 85 % · σ = 0,1 → 101,4 s, 94 % · **σ = 0,2 → 105,6 s, 75 %**.
- 06:30. El reafinado robusto NO pasó la validación (72 mangas: σ = 0 → 101,2 s y 82 % frente a 100,8 s y 82 % del vigente; σ = 0,2 → 106,2 s y 67 % frente a 104,9 s y 75 %): DESCARTADO. En curso en su lugar: rejilla de variantes con más margen en los recortes (`width_margin` +1 y +2, `apex` ×0,7 y ×0,5, `edge_gain` +0,8; ficheros `analysis/out/lh_var_*.json`), 48 mangas a σ = 0 y σ = 0,2 cada una; misma regla de adopción.
- (historial) reafinado ROBUSTO de lighthouse con σ = 0,2
  (`ppo_rl/teacher_params_lh_robusto.json`, log `analysis/out/tune_lh_robusto.log`, ~30 min). **Al terminar, validar** con
  `teacher_eval --tracker --rivals 3 --karts 8 --laps 3 --seeds 21..32 --slots 0 1 2 3 --tracks lighthouse` a σ = 0 y
  σ = 0,2, vigente frente a robusto. Adoptar (copiar a `teacher_params.json`) solo si con σ = 0,2 gana ≥ 2 s y con σ = 0
  no pierde más de 1,5 s. Si se adopta: parar el mixto, reanudar el especialista (`run_dagger.ps1 -Run dagger_lh`,
  1,13 M pasos) 2-3 h con ese profesor y volver a medirlo (referencia: 26 de 28).

- 06:37. **Rejilla de variantes "con margen" del profesor de lighthouse: todas PEORES** (48 mangas; σ = 0 / σ = 0,2):
  margen +1 m 105,8 / 108,4 s · margen +2 m 107,6 / 109,8 · apex ×0,7 105,3 / 109,5 · apex ×0,5 106,2 / 110,1 ·
  edge_gain +0,8 102,2 / 106,2 (vigente: 100,8 / 104,9). Los recortes son justo de donde sale la velocidad: dar margen
  cuesta 4-7 s. **Conclusión: el profesor de lighthouse se queda como está; el especialista está en su techo (~85-93 %
  de victorias contra bots Expert + agentes de prueba). No seguir afinando lighthouse.**
- Lo que queda con margen real: (a) el mixto fuera de lighthouse (medir ~09:00); (b) entrega con dos modelos si (a)
  sale bien; (c) preguntas al usuario (pistas de la liga; PyTorch en la máquina del profesor).

- 07:05. **El mixto estaba estancado** (it 760-1239: gana 34-49 % de sus mangas de entrenamiento, `steer_mae` 0,115,
  `gap` 0,33, sin tendencia). Causa probable: el buffer de 50k muestras = ~8 min de conducción = 4-6 carreras, o sea
  4-6 pistas a la vez; la red aprende esas y olvida las otras 14. **Arreglo: buffer en disco** (`dagger.py
  --disk-buffer`, `run_dagger.ps1 -Buffer 300000 -Disk`): los frames van a `runs/ppo_rl/<run>/buffer_frames.u8`
  (7,7 GB en C:, NVMe; se recrea vacío en cada arranque), con lecturas ordenadas; cada 10 iteraciones se re-mapea para
  soltar páginas. De paso libera ~1,4 GB de RAM. **`dagger_mix` reiniciado 07:02 (it 1250) así:**
  `& '<ruta>\ppo_rl
un_dagger.ps1' -Run dagger_mix -Buffer 300000 -Disk` (USAR ESTE COMANDO si hay que relanzarlo).
  Copia del modelo previo: `dagger_mix/policy_27_0700_bufpeq.pt`. El buffer tarda ~50 min en llenarse.
  **Vigilar:** que `win/race3` y `gap` mejoren respecto a 0,34-0,49 y 0,33 en las próximas 2-3 h; medir fuera de
  lighthouse hacia las 10:00 (en vez de las 09:00). Si la RAM libre baja de 1 GB, reducir a `-Buffer 200000`.

- 08:00. **El guardián de RAM paró el mixto a las 07:50** (0,35 GB libres, it 1396): el buffer en disco estaba hecho con
  `np.memmap` y sus páginas contaban como RAM del proceso. Guardó `last.pt` y salió limpio. **Rehecho con E/S de
  fichero explícita** (`dagger.DiskFrames`): prueba con 200k muestras → proceso en 0,6 GB y RAM disponible sin bajar;
  120 lotes en 3,1 s. **Relanzado 07:58 (it 1400)** con el mismo comando (`-Buffer 300000 -Disk`): proceso principal
  1,5 GB (antes 3 GB), 3,8 GB libres. En la próxima revisión comprobar que la RAM libre sigue > 2 GB con el buffer
  llenándose (mirar `dagger/buffer` en metrics.jsonl) y que no vuelve a aparecer "RAM libre ... guardo y salgo".

- **10:05. El usuario pidió dejarlo PARADO mientras trabaja. Revisión horaria (cron) BORRADA: nada se relanza solo. Reanudar solo cuando él lo pida** (comando normal: `run_dagger.ps1 -Run dagger_mix -Buffer 300000 -Disk`; ligero: añadir `-Envs 2`).
- **10:00. ENTRENAMIENTO PARADO por falta de RAM: el usuario está usando la PC** (Edge con 38 procesos y 5,6 GB, VS Code
  2,1 GB, Spotify...; quedaban 0,58 GB disponibles y el DAgger estaba paginando a 65 pasos/s). Parado limpio en it
  1669 (`dagger_mix/last.pt` 09:57; copia `policy_27_1000.pt`). Sin nada nuestro corriendo quedan solo 2,5 GB libres.
  **Regla para las revisiones automáticas (mirar `FreePhysicalMemory` con NADA nuestro corriendo):**
  - < 4,5 GB libres → no lanzar nada con gráficos (ni DAgger ni evaluaciones); solo trabajo de CPU ligero.
  - 4,5-6,5 GB → modo ligero: `& '<ruta>\ppo_rl
un_dagger.ps1' -Run dagger_mix -Buffer 300000 -Disk -Envs 2`
    (2 simuladores, ~3 GB).
  - > 6,5 GB → normal: el mismo comando sin `-Envs`.
  En cuanto haya ≥ 2,5 GB libres ADEMÁS del DAgger: medir `dagger_mix/policy_27_1000.pt` fuera de lighthouse
  (official_eval zengarden xr591 snowtuxpeak scotland hacienda black_forest abyss cocoa_temple, seeds 1 2, salida 0).
- Antes de parar (it 1451-1666, buffer en disco llenándose hasta 275k): gana 56-60 % de sus mangas de entrenamiento
  (antes 34-49 %), puesto medio 2,1-2,9, `gap` 0,25-0,33. Mejora moderada; falta confirmarla con carreras oficiales.

### Sesión del 26-nov (lo más reciente va aquí arriba; lo del 22-nov sigue debajo)

**26-nov 09:50: TODO DETENIDO por el usuario.** Revisión horaria (cron) borrada. Nada corre.

- **Entrega lista:** `Proyecto/entrega/` = especialista `dagger_lh/policy_0520.pt` (CPU, `use_stall`). Lighthouse: 14 de 16
  oficiales (media 1,38), 10 de 12 mangas (media 1,42). Probada con `stk_agent play`.
- **Para reanudar:** mixto → `Start-Process pwsh -ArgumentList '-NoExit','-Command',"& '<ruta>\ppo_rl
un_dagger.ps1' -Run
  dagger_mix -Init runs/ppo_rl/dagger_lh/policy_fin_especialista.pt"` (reanuda en it 770, 790k pasos, del last.pt de las
  09:50). Especialista → igual con `-Run dagger_lh` (reanuda en 399k).
- Afinado por pista: quedó a medias en ravenbridge_mansion; `teacher_params.json` = v4 tras gran_paradiso_island.
  Faltan ravenbridge_mansion, volcano_island, black_forest (relanzar el mismo bucle solo con esas).
- Mangas del mixto en abyss: 2 de 4 hechas (1.º y 5.º); zengarden sin hacer.
- **Pendiente principal:** que el mixto alcance al profesor fuera de lighthouse; después entregar mixto + especialista
  (`make_entrega --policy <mixto> --specialist lighthouse=runs/ppo_rl/dagger_lh/policy_0520.pt --device cpu --use-stall`)
  tras repetir `analysis/track_detect_test.py` y medirlo.


**ESTADO 26-nov 06:35 (leer esto primero; lo de abajo es historial)**

- **MEJOR MODELO Y ENTREGA ACTUAL: `runs/ppo_rl/dagger_lh/policy_0520.pt`** (especialista de lighthouse, 2,5 h).
  Oficial lighthouse 16 seeds: **14 victorias, puesto medio 1,38**, victorias en 95-110 s. Mangas contra
  bc/ppo1/dagger1: 8 victorias de 10 (un 3.º y un 4.º), victorias en 94-111 s. La carpeta **`Proyecto/entrega/`**
  ya está generada con él (`make_entrega --policy runs/ppo_rl/dagger_lh/policy_0520.pt --out ../entrega --name
  tux_dagger --device cpu --use-stall --force`) y probada con `stk_agent play`: 1.º en 99,1 s, 4,1 ms por llamada en CPU.
- **Corriendo:** DAgger mixto `dagger_mix` (ver abajo), reiniciado 06:20 en it 170 con una cabeza nueva `track` (la
  red reconoce la pista: acierto 0,98-1,00 a los pocos minutos). Log: `... stall rec/fp pista acc`.
  Afinado por pista (3 procesos): hecha cocoa_temple (147,9 → 136,7); candela_city en curso.
- **Plan de entrega con dos modelos (si el mixto sale bien fuera de lighthouse):** el agente carga el mixto y el
  especialista; con la cabeza `track` del mixto decide en los primeros 2 s de carrera si la pista es lighthouse y, si
  lo es, conduce el especialista. FALTA implementarlo en `agent.py` (clave de manifiesto p. ej.
  `"specialists": {"lighthouse": "weights/policy_lighthouse.pt"}`) y en `make_entrega.py`, y medirlo.
- Especialista: `runs/ppo_rl/dagger_lh/last.pt` (399k pasos) se puede reanudar con `run_dagger.ps1 -Run dagger_lh`
  cuando el mixto termine (no caben los dos a la vez en RAM). Entre 1 h y 2,5 h mejoró (12 → 14 de 16).

- 06:30. Mangas completas del especialista `policy_0520`: **10 victorias de 12, puesto medio 1,42, 102,6 s**
  (`runs/heats/lh_0520`). Sigue siendo el modelo de `Proyecto/entrega/`.
- 06:55. **Agente con dos modelos IMPLEMENTADO** (`agent.py`: clave `"specialists": {"lighthouse": "policy_lighthouse.pt"}`;
  `make_entrega --specialist lighthouse=<pt>`): el principal reconoce la pista con su cabeza `track` en las primeras
  15 decisiones (umbral de confianza 0,8) y pasa al especialista si existe para esa pista. Prueba con
  `dagger_mix/policy_0640.pt` (solo 30 min de mixto) + `dagger_lh/policy_0520.pt`, salida 2, seed 1
  (`../entrega_prueba_dos`, `runs/official_eval/prueba_dos`): lighthouse detectada (p = 0,97) → especialista → 1.º,
  104,9 s. En hacienda/zengarden/xr591 la cabeza aún duda o falla ("?", "fortmagma", "?"; lleva minutos entrenando y
  la salida de carrera casi no aparece en sus datos) y el mixto aún corre mal ahí (8.º en las tres: viene de un
  especialista que olvidó esas pistas). **Antes de entregar dos modelos:** (1) dejar entrenar el mixto horas;
  (2) comprobar en las 20 pistas que NUNCA detecta "lighthouse" donde no lo es (subir `detect_confidence` a 0,9 y/o
  `detect_decisions` a 45 si hace falta); (3) medir el mixto en las otras pistas.

- 07:15. `python -m ppo_rl.analysis.track_detect_test ../entrega_prueba_dos/agent.json` (salida de las 20 pistas ×
  puestos 0-3, modelo mixto de 50 min `dagger_mix/policy_0705.pt`): **lighthouse detectada 4 de 4 (p ≥ 0,95) y ningún
  falso "lighthouse" en las otras 76 salidas** (la mayor probabilidad de lighthouse fuera de ella: 0,38). En total
  44 de 80 correctas, 33 dudosas, 3 equivocadas (entre otras pistas, sin efecto). Para el cambio de modelo ya sirve;
  repetir el test con el mixto final antes de entregar.
- Afinado por pista: hechas cocoa_temple (147,9 → 136,7), candela_city (121,2 → 116,8), abyss (146,9 → 139,0);
  cornfield_crossing en curso. DAgger mixto: it 305, 313k pasos a las 07:04.
- **Próximo hito (~09:30):** medir `dagger_mix` en zengarden, xr591, snowtuxpeak, scotland, hacienda, black_forest
  (2 seeds, salida 0) y 12 mangas en una pista floja contra bc/ppo1/dagger1 (`heat_eval --track zengarden`).

- 08:33. **Mixto `dagger_mix/policy_0805.pt` (512k pasos) fuera de lighthouse, oficial, seeds 1-2, salida 0:**
  zengarden 7,4 · xr591 7,7 · snowtuxpeak 8,8 · scotland 7,1 · hacienda 1,8 · black_forest 1,3 (media 5,17). Igual
  que el general del 22-nov (`policy_1040`: 8,7 · 7,7 · 8,8 · 8,1 · 1,1 · 1,1): con 50 % lighthouse cada otra pista
  recibía el 2,6 % de los datos (~9k muestras/h); el especialista aprendió con 360k/h.
- Episodios humanos de la clase por pista (`analysis/human_track_stats`): lighthouse 240 de 858 (28 %); luego abyss 57,
  black_forest 47, hacienda 40, cocoa_temple 39, scotland 39, gran_paradiso 34, candela_city 31, cornfield 30,
  sandtrack 30; las demás ≤ 22 (xr591 9, stk_enterprise 12). El curso gira en torno a lighthouse.
- 08:40. **`dagger_mix` reiniciado (it 580) con `track_weights` nuevos:** lighthouse 10 % (la conduce el especialista)
  y el resto en proporción a esos episodios (abyss 9,9 %, black_forest 8,1 %, hacienda 6,9 %, ... xr591 1,7 %).
- En curso: mangas de `policy_0805` contra bc/ppo1/dagger1 en abyss y zengarden (4 cada una):
  `runs/night_logs/heats_mix_0805_{abyss,zengarden}.log`. Lo que cuenta en la liga es el puesto ENTRE AGENTES.
- Afinado por pista: hechas además cornfield_crossing (158,4 → 142,0) y snowmountain (137,0 → 128,7);
  gran_paradiso_island en curso; faltan ravenbridge_mansion, volcano_island, black_forest.
- **Reparto de noches que quedan (propuesta):** mixto hasta que el usuario pare; antes de entregar, 2-3 h más de
  especialista (`run_dagger.ps1 -Run dagger_lh`, reanuda en 399k) si hay tiempo; entrega = mixto + especialista.

**ESTADO 26-nov 05:20 (leer esto primero; lo de las 03:25 de abajo queda como historial)**

- **Corriendo:** DAgger MIXTO `dagger_mix` en ventana visible (`run_dagger.ps1 -Run dagger_mix -Init
  runs/ppo_rl/dagger_lh/policy_fin_especialista.pt`; log `runs/night_logs/dagger_mix.log`; reanuda solo desde
  `runs/ppo_rl/dagger_mix/last.pt`): 50 % lighthouse + 50 % las otras 19 pistas, todo en condiciones de manga
  (8 karts Expert, 3 vueltas, tux, salida 0-3, 3 rivales tux simulados en 3 de 4 entornos). Arrancó 05:15 desde el
  especialista (399k pasos). `teacher_params.json` = v4 tras hacienda (anterior:
  `teacher_params_dagger_until_26nov0515.json`).
- **Por qué mixto:** en lighthouse el alumno ya está cerca del techo del profesor (alumno 75 % de victorias, profesor
  83-90 %; el afinado del profesor en condiciones de manga no mejoró: 101,7 s frente a 101,1 s, descartado), y el
  especialista de 1 h salió igual que `policy_0940` (12 de 16 oficiales, media 2,00; mangas 9 de 12, media 1,58,
  102,8 s, victorias en 94-104 s). El margen grande está en las otras pistas, donde `policy_0940` quedaba 7.º-8.º en
  zengarden, xr591 y snowtuxpeak.
- En curso desde 05:17 (segundo plano, 3 procesos): afinado por pista de las 9 que faltaban (cocoa_temple, candela_city, abyss, cornfield_crossing, snowmountain, gran_paradiso_island, ravenbridge_mansion, volcano_island, black_forest); tras cada pista copia `teacher_params_v4.json` a `teacher_params.json` (el DAgger lo recarga solo). Al terminar: validar cada pista con 24 carreras de 8 frente a `analysis/out/teacher_params_v4_after_hacienda.json` y revertir las que empeoren.
- En curso (segundo plano): evaluación del especialista de 2,5 h (`policy_0520.pt`, `agent_dagger_lh_0520.json`):
  16 oficiales + 12 mangas → `runs/night_logs/eval_lh_0520_lh16.log`, `heats_lh_0520.log`.
- **Modelos candidatos a entregar (todos con el agente actual):** `dagger2/policy_0940.pt` (19 de 24 oficiales; 11 de
  12 mangas), `dagger_lh/policy_0350.pt`, `dagger_lh/policy_0520.pt` (pendiente), y lo que salga de `dagger_mix`.
- **Reglas de decisión:** elegir con ≥ 16 oficiales y ≥ 12 mangas. Para `dagger_mix`, medir cada ~3 h: lighthouse
  (16 oficiales; no debe bajar de 11 de 16) y otras pistas con
  `python -m ppo_rl.official_eval <manifiesto> --tracks zengarden xr591 snowtuxpeak scotland hacienda black_forest
  --seeds 1 2 --slots 0 --out ...` (referencia `policy_1040`: hacienda 1,1 · black_forest 1,1 · scotland 8,1 ·
  zengarden 8,7 · xr591 7,7 · snowtuxpeak 8,8). Si lighthouse baja, subir su peso (track_weights lighthouse: 38).

**ESTADO 26-nov 03:25 (leer esto primero)**

- **Corriendo:** DAgger especialista `dagger_lh` en ventana visible (`run_dagger.ps1 -Run dagger_lh -Init
  runs/ppo_rl/dagger2/policy_0940.pt`; log `runs/night_logs/dagger_lh.log`; run `runs/ppo_rl/dagger_lh`): solo
  lighthouse, 8 karts Expert, 3 vueltas, tux; 3 de 4 entornos en condiciones de manga (salida en 0-3 y 3 rivales
  tux simulados, `ppo_rl/rivals.py`). Arrancó ~02:50 desde `policy_0940.pt`. El afinado por pista se PARÓ a las 03:05 (quitaba CPU: DAgger a 50 pasos/s); hecha además hacienda (140,5 → 122,0; `analysis/out/teacher_params_v4_after_hacienda.json`, sin validar); quedan 9 de las 10
  pistas que faltaban (segundo plano, `analysis/out/tune_tracks.log`, escribe `teacher_params_v4.json`).
- **Modelo a entregar hoy por hoy:** `runs/ppo_rl/dagger2/policy_0940.pt` (lighthouse oficial: 19 victorias de 24).
  Los posteriores del 22-nov son peores: `policy_1240` 13 de 24, `policy_1324` 10 de 16 (y una carrera de 265 s).
- **Entrega:** `python -m ppo_rl.make_entrega --policy <pt> --out ../entrega --name <nombre> --force` crea la carpeta
  autocontenida (agent.json, agent.py, tuxnet/, weights/). Probada con `python -m stk_agent play` desde fuera del
  repo: corre; VRAM de la red 28 MiB (+ contexto CUDA ~0,3 GB); 5,7 ms por llamada. Regenerarla con el modelo final.
- **Mangas (lo nuevo):** `python -m stk_agent league A.json B.json C.json D.json --config configs/evaluation.json
  --out runs/league/x --tracks lighthouse --seeds 1 2 --heat-size 4 --execute` funciona con nuestros manifiestos
  (rivales de prueba: `agent_op_bc.json`, `agent_op_ppo1.json`, `agent_op_dagger1.json`; resumen con
  `python -m ppo_rl.analysis.league_summary runs/league/x`). 4 procesos de agente = ~3,5 GB de RAM: no cabe junto
  al DAgger. `python -m ppo_rl.analysis.trace_heat <manifiestos> --seed N` corre una manga en un solo proceso y la
  traza.
  - Medido con `policy_0940`: en mangas tarda 117,4 / 106,7 / 99,1 / 118,5 / 118,0 s (puestos 2, 1, 1, 5, 5); solo
    contra bots, en las mismas seeds, 97,7 y 100,8 s. **En manga pierde ~10 s** (pocas muestras).
  - El PROFESOR no pierde en mangas simuladas: 72 carreras con 3 rivales → 100,2 s, 1,26, 85 % (sin rivales 101,9 s,
    1,22, 90 %). Hipótesis: al alumno le afecta ver otros tux pegados (nunca los vio: los bots no repiten kart).
  - Perfiles de rival (como conductores, 12 carreras): novato 123,9 s (≈ BC), medio 117,3 s (≈ DAgger v1),
    fuerte 110,2 s. Comando: `teacher_eval --profile novato ...`; mangas del profesor: `teacher_eval --rivals 3`.
- **Cabeza `stall`** (atasco aprendido con etiqueta privilegiada: < 0,5 m de avance en 1 s): se entrena en el DAgger
  (log: `stall recall/falsos positivos`). El agente solo la usa si el manifiesto pone `"use_stall": true`
  (pide rescate tras 2 s seguidos de "atascado"). Activarla al evaluar `dagger_lh` si recall > 0,9 y fp < 0,01.

- 03:47. **Línea base en mangas, `policy_0940` contra bc/ppo1/dagger1 (12 mangas, `runs/heats/base_0940`):
  11 victorias de 12, puesto medio 1,17, siempre el mejor de los agentes, 105,3 s** (dagger1 116,4 s y 3,67; bc y
  ppo1 ~126 s y 7,1). Lo de "pierde 10 s en manga" era ruido de 5 carreras. `heat_eval.py` es el evaluador de mangas
  en un proceso (~3 min por manga; reanudable).
- 04:00. Agente endurecido: `act()` nunca lanza (ante un error repite la última acción acelerando) y carga los pesos
  también con PyTorch antiguo. **En CPU va igual de bien**: `make_entrega --device cpu` → 3,5 ms por llamada (p95
  7,9 ms) y ganó su carrera de prueba (103,3 s). Recomendación: entregar con `"device": "cpu"` (0 VRAM, sin depender
  de CUDA en la máquina del profesor).
- En curso (segundo plano): especialista `policy_0350.pt` (1 h, 157k pasos, `agent_dagger_lh_0350.json` con
  `use_stall`): official_eval 16 seeds (`runs/night_logs/eval_lh_0350_lh16.log`) y luego 12 mangas
  (`runs/night_logs/heats_lh_0350.log`). Referencias 0940: 12 de 16 (1,69) y 11 de 12 mangas (1,17; 105,3 s).

- 04:05. En segundo plano (3 procesos): afinado del profesor de lighthouse en condiciones de manga (`--rivals 3`, 8 karts, salidas 0-3) → `ppo_rl/teacher_params_lh_heats.json`, log `analysis/out/tune_lh_heats.log`. Al terminar: validar con `teacher_eval --tracker --rivals 3 --karts 8 --laps 3 --seeds 1..18 --slots 0 1 2 3 --tracks lighthouse` contra el vigente (100,2 s, 1,26, 85 %); solo copiar a `teacher_params.json` si gana ≥ 1,5 s.

**PENDIENTES (en orden)**

1. A las ~2 h de `dagger_lh` (≈ 05:30): copiar `policy.pt` → `policy_<hora>.pt`, manifiesto con `"use_stall": true`,
   y medir (a) `official_eval` lighthouse seeds 8-23 (referencia 0940: 12 de 16, media 1,69) y (b) mangas en un solo
   proceso contra bc/ppo1/dagger1 (escribir `analysis/heat_eval.py` a partir de `trace_heat.py`: N seeds × 4
   rotaciones, tabla de puestos/tiempos) frente a 0940 en las mismas seeds. Si mejora, es el nuevo modelo a entregar:
   regenerar `../entrega`.
2. Cuando acabe el afinado por pista: validar v4 (24 carreras de 8 por pista) y copiar a `teacher_params.json`.
3. Generalista para otras pistas (por si el profesor no usa solo lighthouse): reanudar `dagger2` con rivales en
   `race3` y `start_slots` 0-3, partiendo de `policy_0940` o del especialista; decidir si entregar un solo modelo o
   dos con detección de pista.
4. Preguntar al usuario: ¿en qué pistas será la liga? ¿la máquina del profesor tiene PyTorch + GPU?


- **Formato probable de la competencia (usuario, 26-nov, ~80 %):** el profesor enfrentará agentes de varios grupos
  por bloques. En el toolkit eso es `python -m stk_agent league <manifiestos> --tracks ... --seeds ... --heat-size 4
  --execute` (`evaluation.league_schedule`): mangas de 4 agentes, **rotando los slots 0-3**, los otros 4 karts
  (slots 4-7) son bots Expert; cuenta `native_position` entre los 8. Todos los agentes externos llevan `tux`
  (`roster.py`: `settings.kart`). Pistas y seeds las elige el profesor (`--tracks` es obligatorio: pueden ser varias).
  Un timeout/caída de CUALQUIER agente invalida la carrera (`action_timeout` 10 s, carga 120 s).
- Entrega: 30-nov. Falta **empaquetar** el agente en una carpeta autocontenida y probarla con el CLI oficial.
- 26-nov 01:40. Nada corría desde el 22-nov 13:25. Reanudado el trabajo nocturno. En curso: comparación de
  modelos con 16 seeds (lighthouse, seeds 8-23): `policy_1240.pt` y `policy_1324.pt` (último del 22-nov) frente a
  `policy_0940.pt` (12 de 16, media 1,69). Logs `runs/night_logs/eval_{1240,1324}_lh16.log`.


- 2026-11-22 02:15. Motor nuevo instalado: `pysupertuxkart2 0.7.4+lookback.1` (wheel del zip del
  profesor, `MarioKart_v3_zip/`), toolkit 0.6.8. Respaldo del motor anterior en `../backup_engine_074`
  y del toolkit en `../backup_src_067`. `doctor --engine --look-back` pasa en esta PC.
- El motor nuevo es determinista pero no idéntico al anterior (IA ~1,3 s más lenta por vuelta de media):
  la referencia `analysis/out/ai_solo.json` se regeneró (la vieja quedó en `ai_solo_engine074.json`).
- Acción de la política: 6 dims `[steer, lon, drift, fire, nitro, look_back]`. `look_back` solo vale
  junto con `fire` y se aplica en la primera mitad de la decisión: la cámara que ve la red siempre
  mira al frente. Checkpoints viejos (5 acciones) se cargan con `model.load_state_compat`.
- Profesor: reglas de ítems de la IA Expert (`teacher.use_item`, `items_mode`: 0 dispara ya, 1 reglas
  solo adelante, 2 + hacia atrás). Medido en 72 carreras (8 karts, 3 vueltas, 4 pistas):
  puesto 5,07 / 5,12 / **4,47**; victorias 18 % / 18 % / **26 %**; lighthouse 4,94 → 3,00.
- DAgger v2 corriendo desde 02:55 en ventana visible: `python -u -m ppo_rl.dagger --config
  ppo_rl/configs/dagger2.yaml --init runs/ppo_rl/dagger/policy_final_20261116.pt --beta0 0.3`
  (log `runs/night_logs/dagger2.log`, run `runs/ppo_rl/dagger2`, sin límite de hora; se reanuda solo
  desde `last.pt` con el mismo comando). Buffer nuevo: 80k muestras ≈ 2,2 GB (antes 40k ≈ 4,4 GB);
  sale solo si la RAM libre baja de 0,8 GB.

- 02:36. El DAgger se paró solo por el guardián de RAM (0,66 GB libres) mientras corrían a la vez el
  afinado y una prueba del experto. Relanzado con `--buffer 50000 --min-free-gb 0.6`. Medido: DAgger =
  proceso principal ~3 GB (sube ~0,6 GB más al llenarse el buffer) + 4 simuladores × 0,7 GB ≈ 6,3 GB;
  VRAM total 3,5 GB. El resto del sistema (VS Code 2,4 GB, Claude 1 GB, Docker Desktop, etc.) usa ~8,7 GB.
  **Presupuesto: con el DAgger corriendo quedan ~2 GB; no lanzar a la vez afinado + experto.**
- Scripts de lanzamiento: `pwsh -File ppo_rl/run_dagger.ps1` y `pwsh -File ppo_rl/run_expert.ps1`
  (ventana visible: `Start-Process pwsh -ArgumentList '-NoExit','-Command',"& '$root\ppo_rl
un_expert.ps1' -Run expert1 -Actors 6 -Solo 2"`; con `-File` falla por los espacios de la ruta).
un_expert.ps1' -Run expert1 -Actors 6 -Solo 2"`; con `-File` falla por los espacios de la ruta).
- Profesor con **derrape planificado** (`skid_mode=1` en `teacher.py`): inicia el derrape cuando hay
  ≥ ~1,1 s de curva sostenida, invierte el mapa de giro del motor mientras derrapa y suelta al salir
  (cobra el mini-turbo). Sin afinar: velocidad media en solitario 21,9 → 22,9 m/s. Parámetros en
  `ppo_rl/teacher_params_v2.json` (los viejos: `teacher_params.json` = v1, usados por el DAgger actual).
  En solitario ya está ≈ IA (103 % del tiempo de la IA con tope 150 % por pista). Pistas flojas:
  snowtuxpeak R (no termina), xr591, cocoa_temple, stk_enterprise.
- `teacher_eval.score` ahora topa cada pista en 150 % (antes una pista fallida dominaba la media).
- Afinado corto `tune3` (14 it) corriendo en segundo plano → `teacher_params_v2.json`, log
  `analysis/out/tune3.log`.
- **Experto RL** escrito y probado (`ppo_rl/expert.py`): PPO residual sobre el profesor, actores con
  red en NumPy (~600-900 pasos/s con 4 actores). Guarda `runs/ppo_rl/<run>/last.pt` (reanudable) y
  `expert.npz` (para `teacher_eval --expert` y `dagger --expert`). Lanzarlo cuando termine `tune3`:
  `run_expert.ps1 -Run expert1 -Actors 6 -Solo 2`.

- 03:05. `tune3` terminó (score 102,5 → 101,7). **Profesor v2 (derrape + ítems) en las 72 carreras de
  referencia: puesto 2,38, 65 % victorias, 126,4 s** (v1 con ítems: 4,47, 26 %, 134,4 s). Por pista:
  hacienda 1,67 · scotland 1,56 · lighthouse 3,00 (61 % victorias) · zengarden 3,28. Guardado en
  `analysis/out/race72_teacher_v2.json`. Comando de referencia:
  `python -m ppo_rl.teacher_eval --params ppo_rl/teacher_params_v2.json --karts 8 --laps 3 --seeds 1 2 3 4 5 6
  --slots 0 3 7 --tracks lighthouse zengarden scotland hacienda --workers 4` (o `--expert runs/ppo_rl/expert1/expert.npz`).
- `teacher_params.json` = copia de v2 desde las 03:03 (el DAgger lo recargó en caliente; v1 quedó en
  `teacher_params_v1_20261116.json`). El DAgger v2 imita ya al profesor con derrape: vigilar que
  `steer_mae` vuelva a bajar (subió a ~0,10 al cambiar las etiquetas) y el puesto en `race3`.
- 03:03. **Experto RL `expert1` corriendo** en ventana visible (`run_expert.ps1 -Run expert1 -Actors 6 -Solo 2`,
  log `runs/night_logs/expert1.log`, métricas `runs/ppo_rl/expert1/metrics.jsonl`). Criterio de éxito:
  superar 2,38 / 65 % en el comando de referencia. Si tras ~3 h no mejora al profesor (mirar
  `race/rank`, `race/win`, `solo/v` en el log frente a su valor inicial), revisar: ruido (`std`),
  `LOGIT_BIAS`, recompensa.

- 03:39. El experto NO había arrancado a las 03:03 (lanzado con `-File` y la ruta con espacios lo rompió).
  Relanzado con `-Command`: corre a ~1100 pasos/s junto al DAgger; RAM libre ~3 GB, VRAM 3,6 GB.
- DAgger v2 (it 229, 230k pasos): con el profesor de derrape `steer_mae` ~0,105 (antes 0,07) y gana
  ~17-25 % de las `race3` de entrenamiento (antes 0-10 %); puesto medio global ~3,0-3,1.

- 04:40. Experto `expert1` tras 4,4 M pasos (1 h): 72 carreras → puesto 2,54, 65 % (profesor 2,38, 65 %);
  solitario 104,8 (profesor 101,7). **Aún no mejora al profesor.** Sigue corriendo con 4 actores
  (`run_expert.ps1 -Run expert1 -Actors 4 -Solo 2`) para no frenar al DAgger; volver a medir cada ~3 h con
  `teacher_eval --expert runs/ppo_rl/expert1/expert.npz` (copiar antes el .npz). Si a los ~20 M pasos
  sigue sin superar 2,3 / 67 %, pararlo y usar la CPU para afinar el profesor por pista (lighthouse primero).
- 04:45. **Alumno DAgger v2 (`policy_0445.pt`, 420k pasos), oficial lighthouse 5 seeds: puestos 5,1,1,8,8
  (media 4,6; 2 victorias; mejor 104,7 s; peor 133,9 s).** Rápido pero irregular. VRAM total durante la
  evaluación con el DAgger entrenando a la vez: 4,1 GB (límite del profesor 5 GB solo para el agente).
- 05:00. **SkidTracker** (`features.py`, `env.skid_remap: true` en `dagger2.yaml`): la red predice el giro
  deseado y una regla fija lo traduce al giro del motor mientras derrapa (estado llevado con las acciones
  propias + enfriamiento de 12 decisiones; el profesor respeta el mismo enfriamiento). El profesor
  ejecutado así rinde igual: 2,38 / 69 % (directo: 2,32 / 67 %; lighthouse 1,72-1,83, ~80 % victorias, 107,5 s).
  `dagger2.yaml` además fija `kart: tux` (el oficial). DAgger reanudado a las 05:01 desde it 460
  (copia previa: `runs/ppo_rl/dagger2/last_before_skidremap.pt`); `steer_mae` bajó de 0,10 a ~0,08.
  OJO: los `policy.pt` nuevos llevan `skid_remap` en su config y `agent.py` lo aplica solo.
- Aviso: al parar con Ctrl+C a veces la ventana corta antes del guardado final; se pierde como mucho lo
  hecho desde el último checkpoint (cada 10 iteraciones ≈ 2 min en DAgger, 25 it en el experto).
- **Siguiente revisión:** copiar `runs/ppo_rl/dagger2/policy.pt` a `policy_<hora>.pt`, crear su
  `agent_dagger2_<hora>.json` (como `agent_dagger2_0445.json`) y correr
  `python -m ppo_rl.official_eval ppo_rl/agent_dagger2_<hora>.json --tracks lighthouse --seeds 42 1 2 3 4
  --slots 0 --out runs/official_eval/dagger2_<hora>_lh` (parar antes el experto si la RAM libre < 2,5 GB).
  Comparar con 4,6 / 2 victorias.

- 05:40. **Alumno `policy_0540.pt` (600k pasos), oficial lighthouse 5 seeds: puestos 8,1,1,1,1 (80 % victorias;
  mejor 103,7 s).** A las 04:45 era 5,1,1,8,8. La seed 42 (la de `evaluation.json`) sale 8.º con 121 s las dos veces.
- Herramienta nueva `python -m ppo_rl.analysis.trace_race <manifest> --seed 42`: traza por segundos de una carrera
  oficial. En la seed 42 el kart recibe 3 explosiones y 2 aplastamientos de matamoscas (velocidad fija 11,5 m/s)
  yendo 1.º-3.º en el pelotón: pierde por ataques de los bots, no por conducción. Hallazgos de despliegue:
  1. El agente disparaba SIEMPRE (la cabeza `fire` se entrenaba con máscara y en despliegue no hay máscara):
     gastaba cada ítem al recogerlo. Arreglado: el DAgger entrena `fire`/`nitro`/`look_back` sin máscara y
     el alumno actúa sin máscara también al entrenar (reanudado 05:54 desde it 630).
  2. En otra pasada estuvo 50 s parado fuera de pista sin pedir rescate (la regla de frames iguales no saltó).
     Añadido rescate por velocidad estimada por la red (cabeza auxiliar; MAE ~2 m/s): si no pasa de 2,5 m/s
     durante 2,5 s → rescate (`agent.py`, claves `slow_seconds`/`slow_speed` del manifiesto).
- El harness oficial admite **1 a 4 modelos por carrera** (`evaluation.run_race`): la competencia puede ser con los
  agentes de otros grupos en la misma carrera. Importan: salir desde cualquier puesto, ítems de ataque/defensa.
- Las carreras con bots NO son deterministas (los bots usan azar sin semilla): las 72 carreras de referencia tienen
  ruido de ±0,3 puestos (el mismo profesor v2 dio 2,32, 2,38 y 2,01). Para comparar usar ≥ 144 carreras o el tiempo.
- 06:05. Profesor v3 en pruebas: recoger nitro/cajas y esquivar plátanos (`collect_reach`, `collect_range`,
  `avoid_margin` en `teacher.py`; 0 = desactivado). Primera prueba (72 carreras): con reach 4 + margen 1,2,
  lighthouse 107,6 → 102,8 s; el total no mejora (más salidas de pista en otras pistas). Afinado `tune4`
  (20 it, vuelta en solitario) corriendo en segundo plano → `ppo_rl/teacher_params_v3.json`, log
  `analysis/out/tune4.log`. Al terminar: comparar v2 y v3 con 144+ carreras (`--seeds 1..12`); si v3 gana en
  tiempo sin empeorar puesto, copiarlo a `teacher_params.json` **y reiniciar el DAgger** (el código nuevo del
  profesor solo se carga al reiniciar; parar justo después de una iteración múltiplo de 10).
- El experto RL `expert1` está **en pausa** desde las 05:38 (6,9 M pasos, sin mejora sobre el profesor); su CPU
  se usa para el afinado. Reanudable con `run_expert.ps1 -Run expert1 -Actors 4 -Solo 2`.

- 06:50. `tune4` terminó (`teacher_params_v3.json`; score solitario 102,1 → 99,5, pero con recogida de cajas la
  vuelta en solitario ya no es determinista: al repetir da 101,5). **144 carreras (seeds 1-12, salidas 0/3/7,
  `--tracker`): v2 = 126,4 s, puesto 2,24, 66 % · v3 = 125,9 s, 2,40, 64 %.** Por pista v3 gana en hacienda
  (−2,9 s), scotland (−3,7 s) y lighthouse (puesto 2,47 → 1,75) y pierde en zengarden (98,5 → 103,6 s; ahí
  recoger ítems saca al kart de la trazada; solo esquivar plátanos da 97,8 s).
- Profesor con **ajustes por pista**: el JSON de parámetros admite `"_tracks": {"zengarden": {"collect_reach": 0}}`
  y `Teacher(track, params_dict, nombre_pista)` los aplica (teacher_eval, dagger y expert ya pasan el nombre).
- 07:00. Corriendo en segundo plano `python -m ppo_rl.analysis.pertrack_select` (por pista: base v3 frente a
  no recoger y frente a no recoger ni esquivar; 24 carreras cada una) → `ppo_rl/teacher_params_v3t.json`, log
  `analysis/out/pertrack1.log` (~40 min). **Al terminar:** comparar v3t con v2 en las 144 carreras
  (`--params ppo_rl/teacher_params_v3t.json --tracker --seeds 1..12 --slots 0 3 7 --tracks lighthouse zengarden
  scotland hacienda`); si gana en tiempo y no pierde en puesto, copiar v3t a `teacher_params.json`, reiniciar el
  DAgger (tras una iteración múltiplo de 10) y medir al alumno (official_eval lighthouse 5 seeds).
- DAgger v2 a las 06:38: it 766, 784k pasos, gana ~35-55 % de las `race3` de entrenamiento (ruidoso).

- 07:33. Selección por pista terminada (`analysis/out/pertrack1.log`, `teacher_params_v3t.json`). 24 carreras por
  pista (8 karts, 3 vueltas) con el profesor v3: gana con puesto ≈ 1 en abyss, candela_city, cocoa_temple,
  cornfield, gran_paradiso, hacienda, ravenbridge, volcano_island, snowmountain; **pistas flojas:**
  xr591 (5,5; 6 rescates), snowtuxpeak (5,9), minigolf (4,4), stk_enterprise (3,8), fortmagma (3,7),
  zengarden (2,3), olivermath (2,3), lighthouse (2,1), sandtrack (2,1). Esquivar plátanos ayuda casi siempre;
  recoger ítems solo en la mitad de las pistas.
- 144 carreras de referencia: **v3t = 124,7 s, puesto 2,15, 70 %** (v2: 126,4 s, 2,24, 66 %).
- Lighthouse sola, 72 carreras: v2 = 108,6 s, 1,88, 76 % · v3t = 110,5 s, 2,47, 60 % (dos pasadas iguales de v3t
  dieron 2,47 y 2,74: ese es el ruido). Por eso `teacher_params_v3u.json` = v3t con lighthouse en parámetros v2.
  Con solo 2 bots (3 karts) el profesor queda 2,2 de 3 en lighthouse: **su ritmo puro allí es inferior al de los
  bots** (vuelta en solitario 36,2 s frente a 34,0 s de la IA); en carreras de 8 gana porque los bots se estorban.
- 07:47. DAgger reiniciado con `teacher_params.json` = v3u (copia del anterior:
  `teacher_params_dagger_until_0745.json`; alumno previo: `runs/ppo_rl/dagger2/policy_0745.pt`).
- `teacher_eval --tune N --tune-track <pista>` afina solo los ajustes de una pista (puntúa por tiempo de carrera).
  **Pendiente inmediato:** lanzarlo para lighthouse cuando termine la evaluación oficial en curso:
  `python -u -m ppo_rl.teacher_eval --tune 40 --pop 8 --tune-track lighthouse --tracker --karts 3 --laps 3
  --seeds 1 2 --slots 0 1 2 --workers 8 --params ppo_rl/teacher_params_v3u.json --out ppo_rl/teacher_params_v3u_lh.json`
  y validar con 72 carreras de 8 karts en lighthouse contra 108,6 s / 1,88 / 76 %. Si gana, copiar a
  `teacher_params.json` (el DAgger lo recarga en caliente). Luego lo mismo para las pistas flojas.
- En curso (segundo plano): official_eval de `policy_0745.pt` en lighthouse, 8 seeds
  (`runs/official_eval/dagger2_0745_lh`). Referencia: 05:40 → 8,1,1,1,1.

- 08:00. **Alumno `policy_0745.pt` (990k pasos; ya con `fire` sin máscara), oficial lighthouse 8 seeds
  (42,1..7): puestos 1,3,5,8,1,1,1,1 → media 2,6, 5 victorias de 8; la seed 42 oficial la gana con 109,8 s.**
  La seed 3 tardó 265,9 s (atasco de ~150 s); repetida en traza no se atascó (3.º, 116 s): las carreras no son
  deterministas.
- 08:25. **Rescate recalibrado** (`agent.py`): con el kart forzado contra el borde (`analysis/stuck_probe.py`) la red
  estima 4,5 m/s de mediana estando parado (p90 7,3) y ≥ 17 m/s corriendo; la regla vieja (máx < 2,5 m/s) casi
  nunca saltaba y la política no sabe salir sola de un atasco (84 s parado). Regla nueva: media de la velocidad
  estimada en 4 s < 6,5 m/s → rescate. Verificado: atasco más largo 3,3 s, sin rescates falsos. Vale para
  cualquier checkpoint (está en el agente, no en la red). **Falta repetir la evaluación oficial con esta regla.**
- 08:27. Afinado de lighthouse `tune_lh1` corriendo en segundo plano (40 it; log `analysis/out/tune_lh1.log`;
  salida `teacher_params_v3u_lh.json`). Validar al terminar con 72 carreras de 8 karts (ver punto anterior).

- 08:40. Dos herramientas nuevas y lo que dicen de lighthouse:
  - `python -m ppo_rl.analysis.lap_compare --track lighthouse [--lap 0|1]`: vuelta en solitario tramo a tramo.
    **El profesor actual ya es más rápido que la IA: 32,3 s (salida) y 31,9 s (lanzada) frente a 33,9 y 34,2 s.**
    (El dato "36,2 frente a 34,0" era de los parámetros v2 sin afinar.) Tres vueltas limpias ≈ 97 s.
  - `python -m ppo_rl.analysis.hit_stats --track lighthouse`: en carrera de 8 tarda ~106-109 s. Por carrera:
    0,9 frenazos en seco (explosiones/choques), 0,5 paracaídas, 0,2 aplastamientos, 0,1 bombas; ~9 s por debajo
    de 15 m/s. Lo que separa al profesor de los 97 s son los ataques, no la conducción.
  - Conclusión: en lighthouse el alumno (victorias en 105-110 s) ya corre al ritmo del profesor (106-109 s).
    Queda: regularidad (rescate nuevo), defensa (escudo de chicle si el de atrás lleva tarta/bolo), y las
    demás pistas, donde el alumno NO está medido aún con este profesor.
- **Siguiente:** cuando acabe `tune_lh1`, validarlo; después official_eval del alumno actual (copiar
  `policy.pt` → `policy_<hora>.pt`) en lighthouse (8 seeds) + zengarden, hacienda, scotland, black_forest
  (2 seeds cada una) para ver el efecto del rescate nuevo y cómo va fuera de lighthouse.

- 08:40. **`tune_lh1` terminó: lighthouse, 72 carreras de 8 karts → 103,0 s, puesto 1,07, 94 % de victorias**
  (antes 108,6 s, 1,56, 81 %); vuelta lanzada en solitario 30,1 s (IA 34,2 s); va 9 % fuera de pista (recorta).
  `teacher_params.json` = `teacher_params_v3u_lh.json` desde las 08:41 (recarga en caliente confirmada; anterior en
  `teacher_params_dagger_until_0840.json`). El afinado por pista funciona mucho mejor que el global.
- 08:45. **Afinado por pista del resto** (segundo plano, 19 pistas, las flojas primero, 30 it cada una, 6 procesos):
  va escribiendo `ppo_rl/teacher_params_v4.json` (empezó como copia de v3u_lh), log `analysis/out/tune_tracks.log`,
  copia tras cada pista en `analysis/out/teacher_params_v4_after_<pista>.json`. Durará varias horas. Si se
  interrumpe: relanzar el bucle del historial con las pistas que falten (mismo comando `--tune 30 --pop 8
  --tune-track <pista> --tracker --karts 3 --laps 3 --seeds 1 2 --slots 0 1 2 --params/--out teacher_params_v4.json`).
  **Cada ~2 h (o al terminar):** validar v4 contra el `teacher_params.json` vigente con
  `python -m ppo_rl.analysis.pertrack_select` no sirve (compara variantes); usar `teacher_eval --tracker --karts 8
  --laps 3 --seeds 1..8 --slots 0 3 7 --tracks <pistas ya afinadas>` con cada fichero y, si v4 gana en tiempo en
  esas pistas, copiar v4 a `teacher_params.json` (recarga en caliente; no hace falta reiniciar el DAgger).
- En curso: official_eval de `policy_0745.pt` con el rescate nuevo (`runs/official_eval/dagger2_0745_lh_rescue2`,
  log `runs/night_logs/eval_0745_rescue2.log`); comparar con 1,3,5,8,1,1,1,1.

- 08:50. `policy_0745.pt` con el rescate nuevo, oficial lighthouse 8 seeds: puestos 1,8,1,1,1,6,4,1 (5 victorias;
  victorias en 99,0-106,6 s; peores 120,6-125,1 s). Ya no hay carreras de > 130 s (antes una de 265,9 s). Las malas
  ahora cuestan ~20 s, no 150 s. Referencia para el próximo alumno: media 2,88, 62 % victorias, peor 125 s.
- Profesor: regla de defensa escrita y desactivada (`defend_mode`, escudo de chicle si el de atrás lleva arma);
  medirla con `teacher_eval --set defend_mode=1` (144+ carreras) cuando el afinado por pista deje CPU.
- **Próxima revisión:** (1) evaluar el alumno vigente (`policy.pt` → `policy_<hora>.pt`) en lighthouse 8 seeds: debería
  acercarse a los ~103 s del profesor nuevo; (2) mirar `analysis/out/tune_tracks.log` y validar/copiar v4 como dice el
  punto de las 08:45; (3) si la RAM libre baja de 1,2 GB, no lanzar evaluaciones a la vez que el afinado.

- 09:55. **Alumno `policy_0940.pt` (1,34 M pasos; 1 h imitando al profesor afinado de lighthouse), oficial
  lighthouse 8 seeds: puestos 1,1,1,1,7,1,1,1 → 7 victorias de 8 (88 %), media 1,75; tiempos 98,3-115,2 s en las
  victorias; la mala: 117,7 s.** Mejor modelo hasta ahora: `runs/ppo_rl/dagger2/policy_0940.pt`
  (manifiesto `ppo_rl/agent_dagger2_0940.json`).
- Afinado por pista validado en carreras de 8 (24 por pista): xr591 188,6 s / puesto 5,12 → 172,6 s / 1,58;
  zengarden 96,7 s / 2,71 → 94,5 s / 2,21. snowtuxpeak afinado (131,7 → 114,2 s en su objetivo; sin validar aparte).
  `teacher_params.json` = v4 tras snowtuxpeak desde las 09:56 (anterior: `teacher_params_dagger_until_0955.json`).
  El afinado sigue (minigolf desde 09:53; faltan 15 pistas). Al terminar cada tanda: validar y copiar igual.
- `pwsh -File ppo_rl/stop_all.ps1` para todo (Ctrl+C al DAgger/experto y cierra afinados). SIN PROBAR.
- **Pendientes (orden):** (1) seguir copiando v4 validado al DAgger; (2) evaluar al alumno en otras pistas
  (zengarden, hacienda, scotland, black_forest, xr591; 2-3 seeds); (3) medir `defend_mode=1`; (4) analizar las
  carreras malas que quedan (1 de 8) con `trace_race`; (5) conciencia trasera para `look_back`; (6) decidir si
  retomar el experto RL (en pausa) ahora que el profesor por pista es tan fuerte: probablemente no.

- 11:16. **Alumno `policy_1040.pt` (1,52 M pasos) fuera de lighthouse, oficial, seeds 1 y 2:** hacienda 1,1 ·
  black_forest 1,1 · scotland 8,1 · zengarden 8,7 · xr591 7,7 · snowtuxpeak 8,8 (media 4,83; 5 victorias de 12).
  En zengarden, xr591 y snowtuxpeak el alumno va muy por detrás del profesor (p. ej. snowtuxpeak: alumno 160-173 s,
  profesor ~122 s); sus ajustes por pista son de hace 1-2 h.
- Validado en 24 carreras de 8: minigolf 117,6 s / 4,54 → 112,0 s / 2,62; snowtuxpeak ya estaba (1,3; ~90 %).
  `teacher_params.json` = v4 tras stk_enterprise desde las 11:16 (anterior: `teacher_params_dagger_until_1116.json`).
  Afinado por pista: fortmagma en curso (10:56); faltan 13.
- 11:18. DAgger reiniciado (it 1590) con `track_weights` nuevos en `dagger2.yaml`: lighthouse ×5; zengarden, xr591,
  snowtuxpeak, minigolf, stk_enterprise ×2; scotland ×1,5. Objetivo: que el alumno alcance al profesor en esas pistas.
  **Volver a medir esas pistas en ~3 h** (`official_eval ... --tracks zengarden xr591 snowtuxpeak scotland --seeds 1 2`)
  y lighthouse (8 seeds) para comprobar que no empeora (referencia 7 de 8).

- 11:50. Afinado por pista: hechas lighthouse, zengarden, xr591, snowtuxpeak, minigolf, stk_enterprise (189,2 → 169,3),
  fortmagma (144,4 → 133,5), olivermath (61,5 → 54,4); sandtrack en curso (11:38); faltan 11.
  `teacher_params.json` = v4 tras olivermath (11:40, recarga en caliente).
- **Profesor v4 en las 144 carreras de referencia: 120,7 s, puesto 1,33, 89 % de victorias** (lighthouse 100,8 s, 1,08,
  92 %). Al empezar la noche: v1 = 5,07 de puesto y 18 %; v2 = 126,4 s, 2,24, 66 %.
- `defend_mode=1` (escudo de chicle preventivo) medido en 144 carreras: 122,9 s, 1,56, 82 % → no mejora; queda en 0.

- 12:51. **Alumno `policy_1240.pt` (1,89 M pasos), oficial lighthouse 8 seeds: 6,1,5,1,5,2,1,1 → 4 victorias, media
  2,75** (el de las 09:40: 7 victorias, 1,75). Puede ser ruido (8 carreras) o retroceso por repartir más peso a
  otras pistas. Para decidirlo corre en segundo plano la comparación 0940 frente a 1240 con 16 seeds nuevas (8-23)
  cada uno: `runs/official_eval/dagger2_{0940,1240}_lh16`, logs `runs/night_logs/eval_*_lh16.log` (~50 min).
  **Regla:** el modelo a entregar se elige con ≥ 16 carreras, nunca con 8. Si 1240 sale claramente peor
  (≥ 3 victorias menos de 16), volver a `track_weights` anteriores (solo lighthouse ×5) y reiniciar el DAgger.
- `teacher_params.json` = v4 tras scotland (12:40). Afinado por pista: hacienda en curso; faltan 9.

- **13:25. TODO DETENIDO por el usuario** (va a usar la PC). Revisión horaria (cron) borrada.
  - DAgger parado limpio en it 1970 (2,02 M pasos): `runs/ppo_rl/dagger2/last.pt` 13:24. Reanudar:
    `Start-Process pwsh -ArgumentList '-NoExit','-Command',"& '<ruta>\ppo_rl
un_dagger.ps1' -Run dagger2"`.
  - Afinado por pista interrumpido durante hacienda. Hechas y guardadas: lighthouse, zengarden, xr591, snowtuxpeak,
    minigolf, stk_enterprise, fortmagma, olivermath, sandtrack, scotland (`teacher_params_v4.json` y
    `analysis/out/teacher_params_v4_after_<pista>.json`; `teacher_params.json` = tras scotland). Faltan: hacienda,
    black_forest, cocoa_temple, candela_city, abyss, cornfield_crossing, snowmountain, gran_paradiso_island,
    ravenbridge_mansion, volcano_island (relanzar el mismo bucle solo con esas).
  - Comparación con 16 seeds nuevas (8-23): **0940 terminó: 12 victorias de 16, puesto medio 1,69, victorias en 95,6-111,6 s**. 1240 no llegó a correr (`official_eval` es reanudable). Resultados en `runs/official_eval/
    dagger2_0940_lh16`. Hacienda quedó afinada a medias (sin validar).
  - Mejor modelo medido: `policy_0940.pt` (`agent_dagger2_0940.json`): lighthouse 7 de 8.

## Diagnóstico

El alumno de píxeles ya iguala al profesor; el profesor ≈ IA Expert (pierde ~5 s por carrera contra
el mejor bot). El techo es el profesor. Mecánicas del motor que no explota (kart_characteristics.xml):
derrape ≥1 s → +4,5 m/s durante 3 s; ≥3 s → +6,5 m/s durante 4 s (velocidad máx. base 25 m/s);
nitro +5 m/s; turbo de salida (ya usado).

## Siguiente (en orden)

1. **Experto por RL con estado privilegiado** en el simulador sin gráficos (`ppo_rl/expert_*.py`):
   PPO con MLP sobre features de pista, inicializado imitando al profesor programado; recompensa =
   avance. Objetivo: ganar a los bots con margen. El simulador sin gráficos se puede reutilizar en el
   mismo proceso (67 MB por proceso; 500 dec/s con 8 karts, 1300 en solitario).
2. Cuando el experto supere al profesor programado en `teacher_eval` (carreras 8 karts), usarlo como
   profesor del DAgger (reiniciar DAgger desde su `last.pt`).
3. Conciencia trasera del alumno para `look_back` (hoy dispara hacia atrás "a ciegas").
4. Selección de modelo con 20 carreras oficiales; medir VRAM en ejecución (< 5 GB).
