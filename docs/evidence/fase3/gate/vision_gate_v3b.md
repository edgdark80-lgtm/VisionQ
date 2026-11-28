# Compuerta de calidad — vision (full)

**Resultado: APROBADO ✅** · candidato `3.0-aug2` (sha d9d0cb6d7d75) vs. campeón `2.0-aug`
Commit `85eacfaa`

| Chequeo | Valor | Umbral | Estado |
|---|---|---|---|
| f1_macro_prueba | `0.9717` | >= 0.95 | PASS |
| sin_regresion_f1 | `{"candidato": 0.9717, "campeon": 0.9773}` | caída <= 0.01 | PASS |
| recall_minimo_por_clase | `0.9153` | >= 0.9 | PASS |
| brecha_recall_entre_clases | `0.0847` | <= 0.1 | PASS |
| exactitud_holdout_externo | `0.9667` | >= 0.85 | PASS |
| deteccion_entradas_ajenas | `1.0` | >= 1.0 | PASS |
| latencia_p95 | `22.8` | <= 300 ms | PASS |
| robustez_peor_perturbacion | `{"exactitud": 0.8418, "perturbacion": "Ruido gaussiano σ=30"}` | >= 0.8 | PASS |
| sin_regresion_robustez_media | `{"candidato": 0.9286, "campeon": 0.9266}` | caída <= 0.01 | PASS |
| reproducibilidad_metricas | `0.0` | <= 0.005 | PASS |

## Robustez por perturbación (exactitud)

| Perturbación | Campeón | Candidato |
|---|---|---|
| Ruido gaussiano σ=5 | 0.9605 | 0.952 |
| Ruido gaussiano σ=15 | 0.9463 | 0.9407 |
| Ruido gaussiano σ=30 | 0.839 | 0.8418 |
| Desenfoque r=1 | 0.9605 | 0.9661 |
| Desenfoque r=2.5 | 0.9237 | 0.9153 |
| Brillo +30 % | 0.8842 | 0.8842 |
| Brillo −30 % | 0.952 | 0.9435 |
| Contraste −50 % | 0.7825 | 0.8644 |
| Rotación 90° | 0.9096 | 0.8955 |
| Rotación 180° | 0.9548 | 0.9576 |
| Espejo horizontal | 0.9689 | 0.9605 |
| Reescalado 50 % | 0.9633 | 0.9605 |
| Recorte central 70 % | 0.9605 | 0.952 |
| JPEG calidad 20 | 0.9661 | 0.9661 |
