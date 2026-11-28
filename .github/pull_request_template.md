## Tipo de cambio
- [ ] Código / API  - [ ] Datos  - [ ] Modelo (promoción o rollback)  - [ ] Umbral / política  - [ ] Despliegue (deploy/environments)

## Qué cambia y por qué
<!-- problema → acción → resultado esperado; enlazar la entrada de docs/BITACORA.md -->

## Evidencia
- [ ] CI en verde (lint, validación de datos, pytest, gitops_check, compuerta)
- [ ] Si es modelo: reporte de compuerta adjunto (`reports/gate/*.md`) y run de MLflow
- [ ] Si es umbral: análisis de impacto en escapes vs. carga del revisor (aprobación de Calidad)
- [ ] Si es despliegue: etiqueta de imagen publicada en GHCR y plan de rollback

## Riesgos (matriz de la Fase I)
<!-- R5 sesgo de automatización · R8 deriva · R9 confusor · R10 ciberseguridad … -->
