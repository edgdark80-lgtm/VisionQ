"""Utilidades comunes de MLOps: MLflow, linaje (git + datos) y huellas de artefactos.

Convenciones:
  * Servidor de seguimiento: variable MLFLOW_TRACKING_URI. Por defecto se usa un
    backend SQLite local (mlruns/mlflow.db) que soporta el Model Registry; en CI
    se sube la carpeta mlruns/ como artefacto del workflow.
  * Cada run registra: commit de git, rama, huella del dataset y sha256 del modelo.
    Con eso cualquier predicción auditada se puede ligar al código y datos exactos.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKING_URI = f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}"
DEFAULT_ARTIFACT_ROOT = (ROOT / "mlruns" / "artifacts").as_uri()

VISION_MODEL_NAME = "visionq-vision"
FAILURE_MODEL_NAME = "visionq-failure"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_fingerprint(paths: list[Path]) -> str:
    """Huella reproducible de un conjunto de archivos (nombre + contenido)."""
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()[:16]


def git_info() -> dict:
    def _run(*args: str) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return "unknown"
    return {
        "git_commit": os.environ.get("GITHUB_SHA") or _run("rev-parse", "HEAD"),
        "git_branch": os.environ.get("GITHUB_REF_NAME") or _run("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": _run("status", "--porcelain") not in ("", "unknown"),
    }


def setup_mlflow(experiment: str):
    """Configura MLflow (import diferido: la API en producción no depende de MLflow)."""
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    if uri.startswith("sqlite:///"):
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=os.environ.get("MLFLOW_ARTIFACT_ROOT",
                                                                               DEFAULT_ARTIFACT_ROOT) + f"/{experiment}")
    mlflow.set_experiment(experiment)
    return mlflow


def write_json(path: Path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    return path
