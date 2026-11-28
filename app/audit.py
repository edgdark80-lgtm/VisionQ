"""Registro de auditoría y monitoreo en línea (Fase III).

Cada predicción genera un evento de auditoría inmutable (JSON por línea) que
permite reconstruir, a posteriori, qué modelo decidió qué, con qué entrada y por
qué. Las correcciones del revisor humano se registran como eventos `feedback`
ligados por `request_id`.

Diseño:
  * Sin datos personales: de la imagen solo se guarda su hash SHA-256 y sus
    estadísticos de calidad; de las lecturas de máquina, los valores de sensor.
  * Destino configurable con VISIONQ_AUDIT_LOG_PATH (JSONL). En el contenedor de
    solo lectura se apunta a /tmp (tmpfs) o a un volumen montado.
  * Ventana en memoria (deque) para el resumen operativo de /api/v1/monitoring/summary
    y para la consulta de un evento por request_id.
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np


class AuditLog:
    def __init__(self, path: Path | None = None, window: int = 5000):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events: deque[dict] = deque(maxlen=window)
        self.by_request: dict[str, dict] = {}
        self.feedback: deque[dict] = deque(maxlen=window)
        self._lock = threading.Lock()

    # ------------------------------------------------------------ escritura
    def write(self, event: dict) -> dict:
        event = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}
        with self._lock:
            if event.get("event") == "feedback":
                self.feedback.append(event)
            else:
                self.events.append(event)
                rid = event.get("request_id")
                if rid:
                    self.by_request[rid] = event
                    if len(self.by_request) > self.events.maxlen:  # acota memoria
                        self.by_request.pop(next(iter(self.by_request)))
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def get(self, request_id: str) -> dict | None:
        return self.by_request.get(request_id)

    # ------------------------------------------------------------ resumen
    def summary(self) -> dict:
        with self._lock:
            ev = list(self.events)
            fb = list(self.feedback)
        vis = [e for e in ev if e.get("event") == "inspection"]
        fail = [e for e in ev if e.get("event") == "failure_prediction"]
        out: dict = {"window_events": len(ev), "inspections": len(vis), "failure_predictions": len(fail)}
        if vis:
            n = len(vis)
            lat = np.array([e["latency_ms"] for e in vis])
            out["vision"] = {
                "model_versions": dict(Counter(e["model_version"] for e in vis)),
                "decisions": dict(Counter(e["decision"] for e in vis)),
                "predicted_classes": dict(Counter(e["defect_class"] for e in vis)),
                "manual_review_rate": round(sum(e["decision"] == "REVISION_MANUAL" for e in vis) / n, 4),
                "ood_rate": round(sum(e["out_of_distribution"] for e in vis) / n, 4),
                "mean_confidence": round(float(np.mean([e["confidence"] for e in vis])), 4),
                "mean_intensity": round(float(np.mean([e["quality"]["mean_intensity"] for e in vis])), 2),
                "latency_ms_p50": round(float(np.percentile(lat, 50)), 2),
                "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
            }
        if fail:
            out["failure"] = {
                "model_versions": dict(Counter(e["model_version"] for e in fail)),
                "predictions": dict(Counter(e["prediction"] for e in fail)),
                "mean_probability": round(float(np.mean([e["failure_probability"] for e in fail])), 4),
                "out_of_range_rate": round(sum(bool(e["out_of_training_range"]) for e in fail) / len(fail), 4),
            }
        # La concordancia humano–IA se mide solo sobre decisiones AUTOMÁTICAS (auditoría ciega):
        # en las piezas enviadas a revisión manual la IA no decidió, así que no cuentan (corrección B-08).
        judged = [f for f in fb if f.get("agreed") is not None and f.get("original_decision") != "REVISION_MANUAL"]
        reviewed = [f for f in fb if f.get("original_decision") == "REVISION_MANUAL" and f.get("agreed") is not None]
        out["feedback"] = {
            "n": len(fb),
            "human_ai_agreement": round(sum(f["agreed"] for f in judged) / len(judged), 4) if judged else None,
            "n_blind_audit": len(judged),
            "manual_review_class_hint_accuracy": round(sum(f["agreed"] for f in reviewed) / len(reviewed), 4) if reviewed else None,
        }
        return out
