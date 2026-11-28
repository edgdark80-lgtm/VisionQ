#!/usr/bin/env bash
# =====================================================================
# Ejecutor local del pipeline de VisionQ (mismas etapas que .github/workflows/ci.yml)
# Útil para reproducir la CI en la máquina del desarrollador o en un entorno sin
# GitHub Actions. Deja un log con marca de tiempo y un resumen PASS/FAIL por etapa.
#
#   bash mlops/run_pipeline.sh                 # todas las etapas
#   SKIP_DOCKER=1 bash mlops/run_pipeline.sh   # solo etapas de Python
#   BASE_IMAGE=python:3.11-slim bash mlops/run_pipeline.sh
# =====================================================================
set -u
cd "$(dirname "$0")/.."
TS=$(date +%Y%m%d_%H%M%S)
OUTDIR=${OUTDIR:-docs/evidence/fase3}
mkdir -p "$OUTDIR" reports/runtime
LOG="$OUTDIR/pipeline_local_${TS}.log"
BASE_IMAGE=${BASE_IMAGE:-python:3.11-slim}
DOCKER=${DOCKER:-docker}
IMAGE=visionq:pipeline-${TS}
declare -a RESULTS=()

stage() {  # nombre  comando...
  local name="$1"; shift
  local t0=$(date +%s)
  echo "" | tee -a "$LOG"
  echo "────────── [$(date +%H:%M:%S)] ETAPA: $name" | tee -a "$LOG"
  echo "\$ $*" | tee -a "$LOG"
  if bash -c "$*" >>"$LOG" 2>&1; then
    RESULTS+=("PASS  $(printf '%-46s' "$name") $(( $(date +%s) - t0 ))s"); echo "   -> PASS" | tee -a "$LOG"
  else
    RESULTS+=("FAIL  $(printf '%-46s' "$name") $(( $(date +%s) - t0 ))s"); echo "   -> FAIL" | tee -a "$LOG"
  fi
}

{
  echo "VisionQ · pipeline local · $(date -Iseconds)"
  echo "commit: $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))  dirty: $( [ -n "$(git status --porcelain)" ] && echo sí || echo no )"
  echo "python: $(python --version 2>&1)  base_image: $BASE_IMAGE"
} | tee "$LOG"

stage "1 Lint (ruff)"                          "ruff check app tests scripts training mlops"
stage "2 Validación de datos"                  "python -m mlops.validate_data"
stage "3 Pruebas pytest (código+datos+modelo)" "pytest -q --junitxml=reports/junit.xml"
stage "4 Consistencia GitOps"                  "python -m mlops.gitops_check"
stage "5 Compuerta de calidad (visión, ci)"    "python -m mlops.quality_gate --kind vision --candidate models --mode ci"
stage "6 Compuerta de calidad (fallas)"        "python -m mlops.quality_gate --kind failure --candidate models"

if [ -z "${SKIP_DOCKER:-}" ]; then
  stage "7 Build de imagen Docker"             "$DOCKER build --network host --build-arg BASE_IMAGE=$BASE_IMAGE -t $IMAGE ."
  stage "8 Despliegue local (contenedor)"      "$DOCKER rm -f visionq-pipeline >/dev/null 2>&1; rm -f reports/runtime/audit.jsonl; chmod 777 reports/runtime; \
     $DOCKER run -d --name visionq-pipeline -p 8000:8000 --read-only --tmpfs /tmp \
     -e VISIONQ_AUDIT_LOG_PATH=/audit/audit.jsonl -v \"$PWD/reports/runtime:/audit\" $IMAGE && \
     for i in \$(seq 1 40); do curl -sf localhost:8000/api/v1/health && exit 0; sleep 1; done; exit 1"
  stage "9 Prueba de humo E2E"                 "SMOKE_OUT=reports/runtime/smoke bash scripts/smoke_test.sh http://localhost:8000"
  stage "10 Tráfico simulado (nominal+sensores)" "python -m mlops.simulate_traffic --scenario nominal --n 150 > reports/runtime/sim_nominal.json && \
     python -m mlops.simulate_traffic --scenario sensores --n 300 > reports/runtime/sim_sensores.json"
  stage "11 Monitoreo de deriva"               "python -m mlops.monitor --audit reports/runtime/audit.jsonl --prefix nom- --name pipeline_nominal && \
     python -m mlops.monitor --audit reports/runtime/audit.jsonl --prefix sen- --name pipeline_sensores"
  $DOCKER logs visionq-pipeline > reports/runtime/container.log 2>&1 || true
  $DOCKER rm -f visionq-pipeline >/dev/null 2>&1 || true
fi

{
  echo ""
  echo "══════════ RESUMEN ($(date +%H:%M:%S))"
  printf '%s\n' "${RESULTS[@]}"
} | tee -a "$LOG"
echo "Log completo: $LOG"
! printf '%s\n' "${RESULTS[@]}" | grep -q '^FAIL'
