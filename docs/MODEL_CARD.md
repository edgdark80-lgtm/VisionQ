# Fichas de modelo (Model Cards) — VisionQ v3.0.0

Formato inspirado en Mitchell et al. (2019). Proyecto académico: datos públicos, cifras de negocio simuladas.

## 1. `visionq-vision` 3.0-aug2 (campeón)

| Campo | Valor |
|---|---|
| Tarea | Clasificación de 6 defectos superficiales en acero laminado + disposición (RECHAZO / RETRABAJO / REVISION_MANUAL) |
| Datos | NEU-DET (Song & Yan, 2013): 1 770 imágenes 200×200 (+30 de hold-out externo). Huella `data/manifest.json` |
| Modelo | 374 descriptores de textura (LBP, GLCM, HOG, intensidad) → SVM RBF calibrado (C=3). Aumento ×4 (ruido, desenfoque, rotación, brillo, **contraste 0.3–1.3**, JPEG, reescalado). IsolationForest (100 árboles) + máx. \|z\| para entradas ajenas |
| Métricas (prueba, n=354) | Exactitud 97.18 %, F1-macro 0.972, recall mínimo por clase 0.915 (inclusion) |
| Robustez | Peor perturbación 84.2 % (ruido σ=30); contraste −50 % 86.4 %; media de 14 perturbaciones 92.9 % |
| Hold-out externo | 29/30 (96.7 %) |
| Entradas ajenas | 11/11 a revisión manual (incluye ruido RGB 1200×900, caso E-15) |
| Latencia | p95 22.8 ms en proceso; 29 ms vía API con 1 vCPU |
| Uso previsto | Apoyo al inspector: **toda pieza dudosa va a un humano**; la disposición final es humana en el piloto |
| Fuera de alcance | Aluminio fundido de la planta (dominio distinto); decisiones sin revisión humana; uso comercial del dataset |
| Riesgos conocidos | Brillo +30 % baja a 88.4 % (con 9 % a revisión manual); deriva por lámpara degradada detectada por PSI (ver RB-01); el dataset tiene un par duplicado (patches_101/105) |
| Equidad / paridad | Brecha de recall entre clases 0.085 (umbral ≤ 0.10) |
| Linaje | MLflow run `b7db6888`, registro v3, sha256 `d9d0cb6d7d75`, reporte `docs/evidence/fase3/gate/vision_gate_v3b.md` |

## 2. `visionq-failure` 2.0-hgb-mono (campeón)

| Campo | Valor |
|---|---|
| Tarea | Probabilidad de falla de máquina a partir de 5 sensores + variante de producto |
| Datos | AI4I 2020 (Matzka, 2020), 10 000 registros, 3.39 % de fallas. Advertencia de calidad: 9 fallas sin modo y 18 modos sin falla (inconsistencia documentada) |
| Modelo | HistGradientBoosting (400 iteraciones, lr 0.05, `class_weight=balanced`) con **restricción monótona creciente** en desgaste y esfuerzo (par × desgaste). Umbral 0.84 elegido en validación (máx. F1) |
| Métricas (prueba, n=2 000, 68 fallas) | ROC-AUC 0.984 · PR-AUC 0.901 · precisión 0.950 · recall 0.838 · F1 0.891 · FP 3 · FN 11 |
| Paridad por variante | Recall L 0.842 / M 0.840 / H 0.800 (H con solo 5 positivos: intervalo amplio) |
| Coherencia física | 0 violaciones de monotonía en 100 lecturas reales × 25 niveles de desgaste |
| Limitaciones | Fallas aleatorias (RNF) no son predecibles; el modelo no ve series de tiempo; desplazamientos uniformes de temperatura apenas cambian la predicción (por eso se monitorean las entradas) |
| Linaje | MLflow run `d2418242`, registro v3, sha256 `87c0bcc52abd`, reporte `docs/evidence/fase3/gate/failure_gate.md` |

## 3. Candidatos rechazados (se conservan en el registro)

| Versión | Motivo del rechazo | Reporte |
|---|---|---|
| vision 3.0-cn | 7 de 10 chequeos fallidos: ruido σ=30 68.9 %, ruido gaussiano puro no detectado, F1 0.949 | `gate/vision_gate_v3a.md` |
| failure 1.1-rf | No monótono en desgaste (probabilidad baja al aumentar el desgaste) | `logs/07_train_gate_failure_v1.1.txt` |
