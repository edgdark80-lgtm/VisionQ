"""Envoltorios pyfunc para registrar los modelos de VisionQ en el MLflow Model Registry.

El artefacto de producción sigue siendo el .joblib que carga la API; el envoltorio
permite que el Registry versione ese mismo archivo (sha256 idéntico) y que cualquier
versión registrada pueda cargarse con `mlflow.pyfunc.load_model("models:/<nombre>@champion")`.
"""
from __future__ import annotations

import base64
from pathlib import Path

import mlflow.pyfunc


class VisionQVisionModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from app.services.vision import VisionService
        self.svc = VisionService(Path(context.artifacts["bundle"]), confidence_threshold=0.60)

    def predict(self, context, model_input, params=None):
        """Entrada: DataFrame con columna `image_b64`. Salida: lista de dicts de inspección."""
        return [self.svc.predict_bytes(base64.b64decode(b)) for b in model_input["image_b64"]]


class VisionQFailureModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from app.services.failure import FailureService
        self.svc = FailureService(Path(context.artifacts["bundle"]))

    def predict(self, context, model_input, params=None):
        return self.svc.predict(model_input.to_dict(orient="records"))


def log_bundle(kind: str, bundle_path: Path, registered_name: str | None):
    """Registra el .joblib como modelo pyfunc. Devuelve el ModelInfo de MLflow."""
    root = Path(__file__).resolve().parents[1]
    cls = VisionQVisionModel if kind == "vision" else VisionQFailureModel
    return mlflow.pyfunc.log_model(
        name="model",
        python_model=cls(),
        artifacts={"bundle": str(bundle_path)},
        code_paths=[str(root / "app"), str(root / "mlops")],
        pip_requirements=str(root / "requirements.txt"),
        registered_model_name=registered_name,
    )
