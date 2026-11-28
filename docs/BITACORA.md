# Bitácora de trabajo — Fase III (MLOps / GitOps)

Formato: **problema → acción → resultado**, con la evidencia que lo respalda (rutas relativas a
`docs/evidence/fase3/`). Se registran también los errores: mostrar qué falló y cómo se resolvió
es parte de la trazabilidad del proyecto.

| ID | Fecha | Problema / hallazgo | Acción | Resultado | Evidencia |
|---|---|---|---|---|---|
| B-01 | 2026-11-27 | En el entorno de ejecución (sandbox) Docker Hub y los espejos de imágenes están bloqueados: `docker pull python:3.11-slim` → *Forbidden*. | Se construyó una imagen base equivalente (Ubuntu 24.04 + Python 3.12) con `debootstrap` y se usó el `ARG BASE_IMAGE` que ya tenía el Dockerfile. En GitHub Actions y en la Mac se sigue usando `python:3.11-slim`. | Build local en 41 s; el mismo Dockerfile corre en CI sin cambios. | `logs/pipeline_local_*.log` |
| B-02 | 2026-11-27 | El demonio de Docker no salía a internet (no heredaba el proxy). | Se reinició `dockerd` con `HTTPS_PROXY` y el certificado del proxy en la imagen base. | `pip install` dentro del build funciona. | — |
| B-03 | 2026-11-27 | `train_vision.py` llamaba a `parse_args()` **antes** de declarar `--n-aug`: `--n-aug 0` fallaba con *unrecognized arguments* (bug heredado de la Fase II). | Se reordenó el parser y se añadieron los parámetros de la Fase III (`--feature-version`, `--contrast-min`, `--ood-trees`, `--mlflow`, `--register`). | Entrenamiento parametrizable y registrado en MLflow. | commit `8b93c1c` |
| B-04 | 2026-11-27 | La **primera ejecución** de la validación de datos fue **RECHAZADA**: supuse 300 imágenes por clase en `IMAGES/` y JPEG en escala de grises. | Se revisaron los datos: la copia pública separa 5 imágenes por clase en `Validation_Images/` (295 + 5 = 300) y guarda JPEG en RGB con R = G = B. Se corrigieron los chequeos (no los datos). | APROBADO: 17 chequeos, 0 críticos, 3 advertencias. Hallazgo real: `patches_101` y `patches_105` son duplicados exactos (ambos en entrenamiento; sin fuga a prueba). | `logs/03a_*FAIL.txt`, `logs/03b_*PASS.txt` |
| B-05 | 2026-11-27 | Candidato **3.0-cn** (features 1.1.0, normalización de contraste): corrigió contraste −50 % (78.2 % → 95.2 %) pero la compuerta lo **rechazó 3/10**: ruido σ=30 cayó a 68.9 %, el ruido gaussiano puro dejó de ir a revisión manual y F1 bajó a 0.949. | Se descartó la normalización (queda como versión de features experimental) y se amplió el aumento de contraste a 0.3–1.3 con features 1.0.0 → candidato **3.0-aug2**. | **3.0-aug2 aprobado 10/10**: contraste −50 % 86.4 %, peor caso 84.2 % (σ=30), robustez media 92.86 % vs 92.66 %, F1 0.972 (−0.6 pt, dentro de la tolerancia). | `logs/04_gate_v3a_FAIL.txt`, `logs/06_gate_v3b.txt` |
| B-06 | 2026-11-27 | La compuerta del modelo de fallas descubrió que el Random Forest **no es monótono en el desgaste**: en 136 de 200 lecturas reales la probabilidad baja > 0.02 al aumentar el desgaste (la prueba E-24 de la Fase II solo probó un barrido). Candidato 1.1-rf **rechazado**. | Se entrenó `HistGradientBoostingClassifier` con restricción monótona (+1) en `tool_wear_min` y `strain_min_nm`. | **2.0-hgb-mono aprobado 6/6**: 0 violaciones, PR-AUC 0.875 → 0.901, precisión 0.877 → 0.950 (falsas alarmas 8 → 3), recall igual (0.838), modelo 1.8 MB → 0.5 MB. | `logs/07_*`, `logs/08_*` |
| B-07 | 2026-11-27 | *Profiling*: de 25 ms por imagen, 8 ms eran del IsolationForest (200 árboles). | Se redujo a 100 árboles y se verificó en la compuerta que la detección de entradas ajenas siga en 100 % (11/11, incluido E-15). | IsolationForest 7.95 → 4.41 ms; latencia p95 en compuerta 27.6 → 22.8 ms. | `gate/vision_gate_v3b.md` |
| B-08 | 2026-11-27 | La traza de auditoría de `drl-0000` mostró que una pieza enviada a REVISION_MANUAL contaba como **desacuerdo humano–IA** aunque la IA no decidió. La métrica sobrestimaba el problema (70.6 %). | El feedback guarda `original_decision`; la concordancia se mide solo en decisiones automáticas (auditoría ciega del 20 %). | Concordancia correcta en deriva de iluminación: 88.9 % (crítico < 90 %). | `logs/12a_*`, `logs/13a_*`, `logs/12_*` |
| B-09 | 2026-11-27 | La prueba de humo sobrescribía las evidencias de la Fase II en `docs/evidence/`. | Se restauraron con `git checkout` y se añadió `SMOKE_OUT`. | Evidencia de la Fase II intacta. | commit `114ceed` |
| B-10 | 2026-11-27 | Prueba de carga: con el nuevo modelo de fallas el p95 en `c=1` subió a 43 ms (p50 8 ms). Causa: los hilos OpenMP del boosting compiten en 1 vCPU. | `OMP_NUM_THREADS=1` en el Dockerfile. | `/failure` p95 43 → 10 ms y 81 → 137 req/s; `/inspect` p95 35 → 29 ms. | `logs/14c_*`, `logs/14d_*` |
| B-11 | 2026-11-27 | `models/registry.json` guardaba la lista de 354 archivos de prueba (28 KB) porque el filtro tomaba toda clave `test_*`. | Se excluyó `test_files`. | Registro de 5.5 KB, legible en los PR. | commit `bc4a6a3` |
| B-13 | 2026-11-28 | **Primera ejecución de la CI en GitHub: FALLÓ** el job 2. Sin NEU-DET en el runner, el escenario nominal tuvo 30 imágenes y 4 auditorías: PSI de confianza 0.91 y concordancia 0.75 dispararon alertas CRÍTICAS falsas (ventana demasiado pequeña). | (1) Tamaño mínimo de muestra en las reglas (50 eventos, 15 auditorías → `MUESTRA_INSUFICIENTE`); (2) la CI descarga NEU-DET y simula 150 piezas; (3) prueba automática del caso. | Job 2 en verde en la siguiente ejecución; el monitoreo ya no alerta por ruido estadístico. | `logs/16_ci_github_*_FAIL.txt` |
| B-14 | 2026-11-28 | Al fusionar el PR #1, `cd.yml` corrió en `main` (cambió `deploy/environments/`) e intentó desplegar `v3.0.0` **antes** de que existiera el tag: `docker pull` → *not found* (run 46168316268). | Se publicó el release `v3.0.0` (CD en verde: GHCR → staging → producción) y se agregó a `cd.yml` una verificación explícita de que la imagen declarada ya está publicada. Lección GitOps: primero se publica el artefacto y después se declara en el estado deseado. | Despliegue de `v3.0.0` completo; el error futuro da un mensaje claro. Comprobado: el CD en `main` relanzado tras el PR #3 (run 46172979060) pasó la verificación y desplegó staging con smoke 11/11. | `logs/21_cd_github_main_FAIL_B14_*`, `logs/20_cd_github_tag_v3.0.0_*`, `logs/25_cd_github_main_manual_B14_OK_*` |
| B-12 | 2026-11-27 | Las capturas de MLflow fallaban por *timeout* (la UI intenta telemetría externa) y Swagger UI depende de un CDN bloqueado en el sandbox. | Capturas con espera `load` y cierre de diálogos; Swagger se documenta con `openapi.json` y la UI propia. | 8 capturas reales de MLflow y del frontend. | `capturas/` |

## Ejecuciones reales en GitHub tras la fusión de los PR #1 y #3 (28/11/2026)

| Workflow | Run | Resultado | Qué demuestra |
|---|---|---|---|
| CT · Entrenamiento continuo | 46168316265 (12 min 51 s) | ✅ compuertas 10/10 y 6/6 | Reentrenamiento en un runner limpio con **métricas idénticas** a las locales (F1 0.9717, peor perturbación 0.8418, PR-AUC 0.9012): el pipeline es reproducible |
| CD · Release y despliegue | 46168782443 (tag `v3.0.0`, 2 min 6 s) | ✅ | Imagen `ghcr.io/edgdark80-lgtm/visionq:v3.0.0` (digest `sha256:143335d4…`), staging con smoke 11/11 sirviendo 3.0-aug2 y 2.0-hgb-mono, registro de producción |
| CD en `main` | 46168316268 | ❌ (B-14) | El orden publicar → declarar importa |
| CI en `main` tras el PR #3 | 46170844416 (3 min 31 s) | ✅ | Con la verificación B-14 de `cd.yml` ya en `main`: 68 pruebas, GitOps consistente, compuertas 6/6 y 5/5, smoke 11/11 (`logs/24_*`) |
| CD en `main` (manual) tras el PR #3 | 46172979060 (25 s) | ✅ | La verificación B-14 encontró `v3.0.0` publicada (mismo digest `sha256:143335d4…`) y staging pasó smoke 11/11 (`logs/25_*`) |
| Monitoreo programado | 46169625176 (escenario iluminación) | ✅ + issue #2 | Alerta crítica real abierta por `github-actions[bot]` con señales, dueños y runbooks |

## Decisiones de diseño relevantes (trade-offs)

1. **SVM + descriptores de textura en lugar de la CNN propuesta en la Fase I.** Entrena en CPU en
   5 min, infiere en ~25 ms sin GPU y cabe en la iMac M1 de 8 GB. Se sacrifica capacidad de
   representación (y el mapa de calor tipo Grad-CAM); se compensa con humano en el ciclo,
   detección fuera de distribución y la compuerta de robustez.
2. **Aceptar −0.6 pt de F1 nominal a cambio de +8 pt en el peor caso.** En planta el riesgo está
   en las condiciones de captura degradadas, no en el laboratorio.
3. **Restricción monótona en el modelo de fallas.** Se prefiere un modelo que un técnico de
   mantenimiento pueda creer (más desgaste ⇒ más riesgo) aunque el F1 sin restricción sea similar.
4. **MLflow con backend SQLite + Git como fuente de verdad.** El registro de MLflow da la historia
   de experimentos; `models/registry.json` + `deploy/environments/*.yaml` definen qué corre en
   producción y se cambian solo por PR.
5. **Monitoreo de entradas además de salidas.** En la deriva de sensores (+4 K) la tasa de fallas
   predicha no cambió (3.0 % → 3.3 %): solo el PSI de entrada y la tasa fuera de rango (59 %)
   detectaron el problema.
