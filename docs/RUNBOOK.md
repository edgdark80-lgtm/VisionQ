# Runbook de operación — VisionQ

Cada alerta de `monitoring/alert_rules.yaml` apunta a una entrada de este runbook. Las alertas
críticas del workflow `monitor.yml` abren un issue en GitHub con la etiqueta `monitoreo`.

| Código | Señal | Dueño | Primeras acciones | Escalamiento / decisión |
|---|---|---|---|---|
| **RB-01** Deriva de captura | `psi_mean_intensity`, `psi_dynamic_range`, `psi_noise_sigma`, `ood_rate` | MLOps | 1) Revisar el panel `reports/monitoring/<escenario>/panel.png`. 2) Verificar iluminación (domo), limpieza de lente y exposición de la cámara. 3) Tomar 20 imágenes de control con la pieza patrón. | Si la causa es física → corregir la estación y confirmar PSI < 0.10. Si es un cambio permanente (nueva lámpara, nuevo número de parte) → etiquetar 200 imágenes y lanzar `ct.yml`. |
| **RB-02** Deriva de predicción | `psi_confidence`, `psi_predicted_class` | Líder IA | Comparar la distribución de clases con el plan de producción del turno (¿cambió la mezcla real?). | Si no hay cambio real en la mezcla → tratar como RB-01. |
| **RB-03** Carga del revisor | `manual_review_rate` > 10 % | Calidad | Confirmar con el turno si las piezas marcadas son legítimas. | Ajustar `VISIONQ_CONFIDENCE_THRESHOLD` solo con PR y aprobación de Calidad (cambia el balance escapes vs. carga). |
| **RB-04** Latencia | `latency_p95_ms` > 300 ms | TI/OT | Revisar `/metrics` (histograma), CPU del equipo edge, procesos concurrentes. | Escalar instancias (`max_instances` en `deploy/environments/*.yaml`) o revisar `OMP_NUM_THREADS`. |
| **RB-05** Concordancia humano–IA (riesgo R5) | `human_ai_agreement` < 90 % en auditoría ciega | Calidad | 1) Revisar las trazas de los desacuerdos (`python -m mlops.trace --request-id ...`). 2) Confirmar que el revisor no esté sesgado (rotar revisores). | **Rollback** si la concordancia del modelo anterior era mejor (ver abajo) y abrir CT con las etiquetas corregidas. |
| **RB-06** Deriva de sensores | `psi_<sensor>`, `out_of_range_rate` | Mantenimiento | Verificar calibración de termopares / encoder; comparar con un instrumento patrón. | Si es descalibración → recalibrar; no reentrenar con datos sesgados. |
| **RB-07** Tasa de alarmas | `predicted_failure_rate` > 15 % | Mantenimiento | Validar con inspección física de 5 máquinas marcadas. | Revisar umbral (`VISIONQ_FAILURE_THRESHOLD`) por PR. |

## Rollback (GitOps)

1. `python -m mlops.registry rollback --kind vision --reason "<motivo>"` (restaura `models/archive/...`
   y mueve los alias de MLflow).
2. Cambiar `tag` y `models.vision.version` en `deploy/environments/production.yaml`.
3. Abrir PR → CI (`gitops_check`, pruebas, compuerta) → merge → `cd.yml` despliega.

El simulacro completo está en `docs/evidence/fase3/logs/15_simulacro_rollback.txt`: el chequeo
GitOps **detecta** la inconsistencia mientras el estado deseado no se actualiza y pasa cuando se corrige.

## Reconstruir una decisión (auditoría / reporte 8D)

```bash
python -m mlops.trace --audit /var/log/visionq/audit.jsonl --request-id <id>
curl $URL/api/v1/audit/<id>
```
La traza une: entrada (hash) → decisión y motivo → revisor → versión y sha256 del modelo →
run de MLflow (commit de git y huella de datos) → reporte de la compuerta que lo aprobó.
