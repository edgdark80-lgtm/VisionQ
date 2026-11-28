# Compuerta de calidad — vision (full)

**Resultado: RECHAZADO ❌** · candidato `3.0-cn` (sha f384ee7e292d) vs. campeón `2.0-aug`
Commit `85eacfaa`

| Chequeo | Valor | Umbral | Estado |
|---|---|---|---|
| f1_macro_prueba | `0.949` | >= 0.95 | **FAIL** |
| sin_regresion_f1 | `{"candidato": 0.949, "campeon": 0.9773}` | caída <= 0.01 | **FAIL** |
| recall_minimo_por_clase | `0.8983` | >= 0.9 | **FAIL** |
| brecha_recall_entre_clases | `0.1017` | <= 0.1 | **FAIL** |
| exactitud_holdout_externo | `0.9667` | >= 0.85 | PASS |
| deteccion_entradas_ajenas | `0.9091` | >= 1.0 | **FAIL** |
| latencia_p95 | `23.03` | <= 300 ms | PASS |
| robustez_peor_perturbacion | `{"exactitud": 0.6893, "perturbacion": "Ruido gaussiano σ=30"}` | >= 0.8 | **FAIL** |
| sin_regresion_robustez_media | `{"candidato": 0.8963, "campeon": 0.9266}` | caída <= 0.01 | **FAIL** |
| reproducibilidad_metricas | `0.0` | <= 0.005 | PASS |

## Robustez por perturbación (exactitud)

| Perturbación | Campeón | Candidato |
|---|---|---|
| Ruido gaussiano σ=5 | 0.9605 | 0.9153 |
| Ruido gaussiano σ=15 | 0.9463 | 0.887 |
| Ruido gaussiano σ=30 | 0.839 | 0.6893 |
| Desenfoque r=1 | 0.9605 | 0.935 |
| Desenfoque r=2.5 | 0.9237 | 0.8785 |
| Brillo +30 % | 0.8842 | 0.8616 |
| Brillo −30 % | 0.952 | 0.9492 |
| Contraste −50 % | 0.7825 | 0.952 |
| Rotación 90° | 0.9096 | 0.8475 |
| Rotación 180° | 0.9548 | 0.9379 |
| Espejo horizontal | 0.9689 | 0.935 |
| Reescalado 50 % | 0.9633 | 0.9209 |
| Recorte central 70 % | 0.9605 | 0.9124 |
| JPEG calidad 20 | 0.9661 | 0.9266 |
