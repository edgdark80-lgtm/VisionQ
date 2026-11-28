[ALERTA CRÍTICA] Deriva en escenario iluminacion — run 1
https://github.com/edgdark80-lgtm/VisionQ/issues/2
creado por: github-actions[bot] · 2026-11-28T17:19:37Z

# Monitoreo VisionQ — escenario «iluminacion»

Eventos analizados: 252 · estado global: **CRITICAL**

| Señal | Valor | Umbral aviso / crítico | Estado | Dueño | Runbook |
|---|---|---|---|---|---|
| psi_mean_intensity | 0.5778 | 0.1 / 0.25 | 🔴 CRITICAL | MLOps | RB-01 Deriva de captura |
| psi_dynamic_range | 1.8328 | 0.1 / 0.25 | 🔴 CRITICAL | MLOps | RB-01 Deriva de captura |
| psi_noise_sigma | 1.6844 | 0.1 / 0.25 | 🔴 CRITICAL | MLOps | RB-01 Deriva de captura |
| psi_confidence | 0.3012 | 0.1 / 0.25 | 🔴 CRITICAL | Líder IA | RB-02 Deriva de predicción |
| psi_predicted_class | 0.0628 | 0.1 / 0.25 | 🟢 OK | Calidad | RB-02 Deriva de predicción |
| manual_review_rate | 0.11 | 0.05 / 0.1 | 🔴 CRITICAL | Calidad | RB-03 Carga del revisor |
| ood_rate | 0.055 | 0.02 / 0.05 | 🔴 CRITICAL | MLOps | RB-01 Deriva de captura |
| latency_p95_ms | 19.95 | 200 / 300 | 🟢 OK | TI/OT | RB-04 Latencia |
| human_ai_agreement | 0.8 | 0.95 / 0.9 | 🔴 CRITICAL | Calidad | RB-05 Concordancia humano-IA (R5) |

