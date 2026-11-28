# Monitoreo VisionQ — escenario «deriva_iluminacion»

Eventos analizados: 184 · estado global: **CRITICAL**

| Señal | Valor | Umbral aviso / crítico | Estado | Dueño | Runbook |
|---|---|---|---|---|---|
| psi_mean_intensity | 0.6503 | 0.1 / 0.25 | 🔴 CRITICAL | MLOps | RB-01 Deriva de captura |
| psi_dynamic_range | 1.9053 | 0.1 / 0.25 | 🔴 CRITICAL | MLOps | RB-01 Deriva de captura |
| psi_noise_sigma | 1.7635 | 0.1 / 0.25 | 🔴 CRITICAL | MLOps | RB-01 Deriva de captura |
| psi_confidence | 0.2789 | 0.1 / 0.25 | 🔴 CRITICAL | Líder IA | RB-02 Deriva de predicción |
| psi_predicted_class | 0.0936 | 0.1 / 0.25 | 🟢 OK | Calidad | RB-02 Deriva de predicción |
| manual_review_rate | 0.1067 | 0.05 / 0.1 | 🔴 CRITICAL | Calidad | RB-03 Carga del revisor |
| ood_rate | 0.0333 | 0.02 / 0.05 | 🟡 WARNING | MLOps | RB-01 Deriva de captura |
| latency_p95_ms | 25.85 | 200 / 300 | 🟢 OK | TI/OT | RB-04 Latencia |
| human_ai_agreement | 0.8889 | 0.95 / 0.9 | 🔴 CRITICAL | Calidad | RB-05 Concordancia humano-IA (R5) |
