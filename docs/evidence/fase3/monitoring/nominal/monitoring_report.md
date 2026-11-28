# Monitoreo VisionQ — escenario «nominal»

Eventos analizados: 170 · estado global: **OK**

| Señal | Valor | Umbral aviso / crítico | Estado | Dueño | Runbook |
|---|---|---|---|---|---|
| psi_mean_intensity | 0.022 | 0.1 / 0.25 | 🟢 OK | MLOps | RB-01 Deriva de captura |
| psi_dynamic_range | 0.0311 | 0.1 / 0.25 | 🟢 OK | MLOps | RB-01 Deriva de captura |
| psi_noise_sigma | 0.0205 | 0.1 / 0.25 | 🟢 OK | MLOps | RB-01 Deriva de captura |
| psi_confidence | 0.0514 | 0.1 / 0.25 | 🟢 OK | Líder IA | RB-02 Deriva de predicción |
| psi_predicted_class | 0.0247 | 0.1 / 0.25 | 🟢 OK | Calidad | RB-02 Deriva de predicción |
| manual_review_rate | 0.0 | 0.05 / 0.1 | 🟢 OK | Calidad | RB-03 Carga del revisor |
| ood_rate | 0.0 | 0.02 / 0.05 | 🟢 OK | MLOps | RB-01 Deriva de captura |
| latency_p95_ms | 31.6 | 200 / 300 | 🟢 OK | TI/OT | RB-04 Latencia |
| human_ai_agreement | 1.0 | 0.95 / 0.9 | 🟢 OK | Calidad | RB-05 Concordancia humano-IA (R5) |
