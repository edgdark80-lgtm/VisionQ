"""VisionQ API (FastAPI).

Expone dos módulos de IA a través de una API REST versionada (/api/v1):
  * Inspección visual de defectos superficiales (NEU-DET).
  * Predicción de fallas de máquina (AI4I 2020).
Además sirve el frontend estático en "/" y la documentación OpenAPI en /docs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.audit import AuditLog
from app.config import get_settings
from app.schemas import (
    BatchFailureRequest,
    BatchFailureResponse,
    BatchInspectionResponse,
    ErrorResponse,
    FailurePrediction,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    InspectionResult,
    MachineReading,
)
from app.services.failure import FailureService
from app.services.vision import InvalidImageError, VisionService

settings = get_settings()


# ---------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
                   "logger": record.name, "msg": record.getMessage()}
        payload.update(getattr(record, "extra_fields", {}))
        return json.dumps(payload, ensure_ascii=False)


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("visionq")
logger.handlers = [handler]
logger.setLevel(settings.log_level)
logger.propagate = False

# ---------------------------------------------------------------- estado
STATE: dict = {"started": time.time(), "vision": None, "failure": None}
METRICS = {"requests": Counter(), "errors": Counter(), "latency_ms_sum": Counter(),
           "decisions": Counter(), "failure_predictions": Counter()}
LATENCY_BUCKETS_MS = (25, 50, 100, 200, 300, 500, 1000, 2500)
LATENCY_HIST: dict[str, list[int]] = {}
AUDIT = AuditLog(settings.audit_log_path, window=settings.audit_window)


@asynccontextmanager
async def lifespan(app: FastAPI):
    for key, cls, fname, kwargs in [
        ("vision", VisionService, "vision_model.joblib",
         {"confidence_threshold": settings.confidence_threshold}),
        ("failure", FailureService, "failure_model.joblib",
         {"threshold_override": settings.failure_threshold}),
    ]:
        try:
            STATE[key] = cls(settings.models_dir / fname, **kwargs)
            logger.info(f"Modelo cargado: {fname}")
        except Exception as exc:  # el servicio arranca en modo degradado
            logger.error(f"No se pudo cargar {fname}: {exc}")
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=("API de VisionQ: inspección visual de defectos superficiales y predicción "
                 "de fallas de máquina. Proyecto académico (datos públicos NEU-DET y AI4I 2020)."),
    lifespan=lifespan,
    responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    path = request.url.path
    if path.startswith("/api/"):
        METRICS["requests"][path] += 1
        METRICS["latency_ms_sum"][path] += ms
        hist = LATENCY_HIST.setdefault(path, [0] * (len(LATENCY_BUCKETS_MS) + 1))
        hist[next((i for i, b in enumerate(LATENCY_BUCKETS_MS) if ms <= b), len(LATENCY_BUCKETS_MS))] += 1
        if response.status_code >= 400:
            METRICS["errors"][f"{path}:{response.status_code}"] += 1
        logger.info("request", extra={"extra_fields": {
            "request_id": rid, "method": request.method, "path": path,
            "status": response.status_code, "latency_ms": round(ms, 2)}})
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    return response


# ---------------------------------------------------------------- errores
def _err(request: Request, status: int, error: str, detail=None) -> JSONResponse:
    return JSONResponse(status_code=status, content=ErrorResponse(
        error=error, detail=detail, request_id=getattr(request.state, "request_id", None)).model_dump())


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    detail = [{"campo": ".".join(str(x) for x in e["loc"]), "mensaje": e["msg"]} for e in exc.errors()]
    return _err(request, 422, "Datos de entrada inválidos", detail)


@app.exception_handler(HTTPException)
async def http_handler(request: Request, exc: HTTPException):
    return _err(request, exc.status_code, str(exc.detail))


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    logger.exception("Error no controlado")
    return _err(request, 500, "Error interno del servidor")


# ---------------------------------------------------------------- dependencias
async def require_api_key(x_api_key: str | None = Header(default=None)):
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="API key inválida o ausente (header X-API-Key)")


def vision_service() -> VisionService:
    if STATE["vision"] is None:
        raise HTTPException(status_code=503, detail="Modelo de inspección visual no disponible")
    return STATE["vision"]


def failure_service() -> FailureService:
    if STATE["failure"] is None:
        raise HTTPException(status_code=503, detail="Modelo de predicción de fallas no disponible")
    return STATE["failure"]


async def _read_upload(file: UploadFile) -> bytes:
    limit = int(settings.max_upload_mb * 1024 * 1024)
    if file.content_type not in settings.allowed_image_types:
        raise HTTPException(status_code=415,
                            detail=f"Tipo no soportado: {file.content_type}. Permitidos: "
                                   + ", ".join(settings.allowed_image_types))
    data = await file.read(limit + 1)
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Archivo vacío")
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"Archivo mayor a {settings.max_upload_mb} MB")
    return data


def _audit_inspection(request_id: str, result: dict, data: bytes, svc: VisionService) -> None:
    AUDIT.write({
        "event": "inspection", "request_id": request_id,
        "model_name": "visionq-vision", "model_version": svc.model_version, "model_sha256": svc.sha256[:12],
        "feature_version": svc.feature_version, "input_sha256": hashlib.sha256(data).hexdigest()[:16],
        "filename": result["filename"], "defect_class": result["defect_class"],
        "confidence": result["confidence"], "decision": result["decision"],
        "decision_reason": result["decision_reason"], "out_of_distribution": result["out_of_distribution"],
        "ood_score": result["ood_score"], "quality": result["quality"], "latency_ms": result["latency_ms"],
        "confidence_threshold": svc.confidence_threshold})


def _audit_failure(request_id: str, reading: dict, result: dict, svc: FailureService) -> None:
    AUDIT.write({
        "event": "failure_prediction", "request_id": request_id,
        "model_name": "visionq-failure", "model_version": svc.model_version, "model_sha256": svc.sha256[:12],
        "inputs": reading, "failure_probability": result["failure_probability"],
        "threshold": result["threshold"], "prediction": result["prediction"],
        "risk_level": result["risk_level"], "out_of_training_range": result["out_of_training_range"],
        "latency_ms": result["latency_ms"]})


# ---------------------------------------------------------------- endpoints
@app.get("/api/v1/health", response_model=HealthResponse, tags=["Sistema"])
async def health():
    models = {"vision": STATE["vision"] is not None, "failure": STATE["failure"] is not None}
    return HealthResponse(status="ok" if all(models.values()) else "degraded",
                          version=settings.app_version, environment=settings.environment,
                          uptime_s=round(time.time() - STATE["started"], 1), models=models)


@app.get("/api/v1/models", tags=["Sistema"])
async def models_info():
    return {
        "vision": None if STATE["vision"] is None else {
            **STATE["vision"].meta, "classes": STATE["vision"].classes,
            "confidence_threshold": STATE["vision"].confidence_threshold},
        "failure": None if STATE["failure"] is None else STATE["failure"].meta,
    }


@app.get("/api/v1/metrics", tags=["Sistema"])
async def metrics():
    avg = {p: round(METRICS["latency_ms_sum"][p] / n, 2) for p, n in METRICS["requests"].items()}
    return {"requests": dict(METRICS["requests"]), "errors": dict(METRICS["errors"]),
            "avg_latency_ms": avg, "inspection_decisions": dict(METRICS["decisions"]),
            "failure_predictions": dict(METRICS["failure_predictions"])}


@app.post("/api/v1/inspect", response_model=InspectionResult, tags=["Inspección visual"],
          dependencies=[Depends(require_api_key)],
          responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
                     415: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
async def inspect(request: Request,
                  file: UploadFile = File(..., description="Imagen JPG/PNG/BMP/TIFF de la superficie"),
                  svc: VisionService = Depends(vision_service)):
    data = await _read_upload(file)
    try:
        result = await run_in_threadpool(svc.predict_bytes, data, file.filename)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    METRICS["decisions"][result["decision"]] += 1
    result["request_id"] = request.state.request_id
    _audit_inspection(request.state.request_id, result, data, svc)
    return result


@app.post("/api/v1/inspect/batch", response_model=BatchInspectionResponse, tags=["Inspección visual"],
          dependencies=[Depends(require_api_key)])
async def inspect_batch(request: Request, files: list[UploadFile] = File(...),
                        svc: VisionService = Depends(vision_service)):
    if len(files) > settings.max_batch_images:
        raise HTTPException(status_code=413, detail=f"Máximo {settings.max_batch_images} imágenes por lote")
    t0 = time.perf_counter()
    results, errors = [], []
    for f in files:
        try:
            data = await _read_upload(f)
            r = await run_in_threadpool(svc.predict_bytes, data, f.filename)
            METRICS["decisions"][r["decision"]] += 1
            r["request_id"] = f"{request.state.request_id}-{len(results)}"
            _audit_inspection(r["request_id"], r, data, svc)
            results.append(r)
        except (HTTPException, InvalidImageError) as exc:
            errors.append(ErrorResponse(error=f.filename or "archivo",
                                        detail=getattr(exc, "detail", str(exc)),
                                        request_id=request.state.request_id))
    return {"count": len(results), "results": results, "errors": errors,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


@app.post("/api/v1/failure/predict", response_model=FailurePrediction, tags=["Predicción de fallas"],
          dependencies=[Depends(require_api_key)])
async def failure_predict(request: Request, reading: MachineReading,
                          svc: FailureService = Depends(failure_service)):
    row = reading.model_dump()
    result = (await run_in_threadpool(svc.predict, [row]))[0]
    METRICS["failure_predictions"][result["prediction"]] += 1
    result["request_id"] = request.state.request_id
    _audit_failure(request.state.request_id, row, result, svc)
    return result


@app.post("/api/v1/failure/predict/batch", response_model=BatchFailureResponse,
          tags=["Predicción de fallas"], dependencies=[Depends(require_api_key)])
async def failure_predict_batch(request: Request, body: BatchFailureRequest,
                                svc: FailureService = Depends(failure_service)):
    if len(body.readings) > settings.max_batch_records:
        raise HTTPException(status_code=413, detail=f"Máximo {settings.max_batch_records} registros por lote")
    t0 = time.perf_counter()
    rows = [r.model_dump() for r in body.readings]
    results = await run_in_threadpool(svc.predict, rows)
    for i, (row, r) in enumerate(zip(rows, results)):
        METRICS["failure_predictions"][r["prediction"]] += 1
        r["request_id"] = f"{request.state.request_id}-{i}"
        _audit_failure(r["request_id"], row, r, svc)
    return {"count": len(results), "n_failures_predicted": sum(r["prediction"] == "FALLA_PROBABLE" for r in results),
            "results": results, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


# ---------------------------------------------------------------- operación (Fase III)
@app.post("/api/v1/feedback", response_model=FeedbackResponse, tags=["Operación"],
          dependencies=[Depends(require_api_key)])
async def feedback(body: FeedbackRequest):
    """Registra la confirmación o corrección del revisor humano (humano en el ciclo).

    Alimenta la métrica de concordancia humano–IA (riesgo R5, sesgo de automatización)
    y el conjunto de reentrenamiento.
    """
    original = AUDIT.get(body.request_id)
    if original is None:
        raise HTTPException(status_code=404, detail=f"request_id {body.request_id} no encontrado en la ventana de auditoría")
    agreed = None
    if body.reviewer_label is not None:
        predicted = original.get("defect_class") or original.get("prediction")
        agreed = body.reviewer_label == predicted
    AUDIT.write({"event": "feedback", "request_id": body.request_id, "model_version": original.get("model_version"),
                 "predicted": original.get("defect_class") or original.get("prediction"),
                 "original_decision": original.get("decision") or original.get("prediction"),
                 "reviewer_label": body.reviewer_label, "reviewer_decision": body.reviewer_decision,
                 "reviewer": body.reviewer, "comment": body.comment, "agreed": agreed})
    return {"request_id": body.request_id, "agreed": agreed, "stored": True}


@app.get("/api/v1/audit/{request_id}", tags=["Operación"])
async def audit_event(request_id: str):
    """Reconstruye una decisión: modelo, versión, hash del artefacto, entrada (hash) y motivo."""
    ev = AUDIT.get(request_id)
    if ev is None:
        raise HTTPException(status_code=404, detail="Evento no encontrado en la ventana de auditoría")
    fb = [f for f in AUDIT.feedback if f["request_id"] == request_id]
    return {"event": ev, "feedback": fb}


@app.get("/api/v1/monitoring/summary", tags=["Operación"])
async def monitoring_summary():
    """Indicadores operativos sobre la ventana reciente (deriva de salida, revisión manual, latencia)."""
    return AUDIT.summary()


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics():
    """Exposición en formato de texto de Prometheus (sin dependencias adicionales)."""
    from fastapi.responses import PlainTextResponse
    lines = ["# HELP visionq_requests_total Peticiones por ruta", "# TYPE visionq_requests_total counter"]
    lines += [f'visionq_requests_total{{path="{p}"}} {n}' for p, n in METRICS["requests"].items()]
    lines += ["# HELP visionq_errors_total Errores por ruta y código", "# TYPE visionq_errors_total counter"]
    for key, n in METRICS["errors"].items():
        p, code = key.rsplit(":", 1)
        lines.append(f'visionq_errors_total{{path="{p}",code="{code}"}} {n}')
    lines += ["# HELP visionq_decisions_total Decisiones de inspección", "# TYPE visionq_decisions_total counter"]
    lines += [f'visionq_decisions_total{{decision="{d}"}} {n}' for d, n in METRICS["decisions"].items()]
    lines += ["# HELP visionq_failure_predictions_total Predicciones de falla", "# TYPE visionq_failure_predictions_total counter"]
    lines += [f'visionq_failure_predictions_total{{prediction="{d}"}} {n}' for d, n in METRICS["failure_predictions"].items()]
    lines += ["# HELP visionq_request_latency_ms Latencia por ruta", "# TYPE visionq_request_latency_ms histogram"]
    for p, hist in LATENCY_HIST.items():
        cum = 0
        for b, c in zip(LATENCY_BUCKETS_MS, hist):
            cum += c
            lines.append(f'visionq_request_latency_ms_bucket{{path="{p}",le="{b}"}} {cum}')
        lines.append(f'visionq_request_latency_ms_bucket{{path="{p}",le="+Inf"}} {sum(hist)}')
        lines.append(f'visionq_request_latency_ms_sum{{path="{p}"}} {METRICS["latency_ms_sum"][p]:.2f}')
        lines.append(f'visionq_request_latency_ms_count{{path="{p}"}} {sum(hist)}')
    s = AUDIT.summary()
    if "vision" in s:
        v = s["vision"]
        lines += ["# TYPE visionq_manual_review_rate gauge", f"visionq_manual_review_rate {v['manual_review_rate']}",
                  "# TYPE visionq_ood_rate gauge", f"visionq_ood_rate {v['ood_rate']}",
                  "# TYPE visionq_mean_confidence gauge", f"visionq_mean_confidence {v['mean_confidence']}"]
    if s["feedback"]["human_ai_agreement"] is not None:
        lines += ["# TYPE visionq_human_ai_agreement gauge", f"visionq_human_ai_agreement {s['feedback']['human_ai_agreement']}"]
    for name, svc in (("vision", STATE["vision"]), ("failure", STATE["failure"])):
        if svc is not None:
            lines.append(f'visionq_model_info{{model="{name}",version="{svc.model_version}",sha256="{svc.sha256[:12]}"}} 1')
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


# ---------------------------------------------------------------- frontend
@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/ui/")


if settings.frontend_dir.exists():
    app.mount("/ui", StaticFiles(directory=settings.frontend_dir, html=True), name="ui")
