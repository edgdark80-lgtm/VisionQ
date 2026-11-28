"""Evaluación reproducible de un modelo de VisionQ (la usa la compuerta de calidad).

Cada función recibe la ruta a una carpeta con el artefacto (vision_model.joblib o
failure_model.joblib) y devuelve un dict de métricas. Las perturbaciones usan una
semilla fija, de modo que campeón y candidato se comparan sobre exactamente las
mismas imágenes alteradas.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def label_of(name: str) -> str:
    return next(c for c in CLASSES if name.startswith(c))


def _png(img: Image.Image, fmt: str = "PNG", **kw) -> bytes:
    b = io.BytesIO()
    img.save(b, format=fmt, **kw)
    return b.getvalue()


def _noise(im: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    a = np.asarray(im, dtype=np.float64) + rng.normal(0, sigma, (im.height, im.width))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


PERTURBATIONS = {
    "Ruido gaussiano σ=5": lambda im, r: _noise(im, 5, r),
    "Ruido gaussiano σ=15": lambda im, r: _noise(im, 15, r),
    "Ruido gaussiano σ=30": lambda im, r: _noise(im, 30, r),
    "Desenfoque r=1": lambda im, r: im.filter(ImageFilter.GaussianBlur(1)),
    "Desenfoque r=2.5": lambda im, r: im.filter(ImageFilter.GaussianBlur(2.5)),
    "Brillo +30 %": lambda im, r: ImageEnhance.Brightness(im).enhance(1.3),
    "Brillo −30 %": lambda im, r: ImageEnhance.Brightness(im).enhance(0.7),
    "Contraste −50 %": lambda im, r: ImageEnhance.Contrast(im).enhance(0.5),
    "Rotación 90°": lambda im, r: im.rotate(90),
    "Rotación 180°": lambda im, r: im.rotate(180),
    "Espejo horizontal": lambda im, r: im.transpose(Image.FLIP_LEFT_RIGHT),
    "Reescalado 50 %": lambda im, r: im.resize((100, 100)),
    "Recorte central 70 %": lambda im, r: im.crop((30, 30, 170, 170)),
}


def ood_suite(rng: np.random.Generator) -> dict[str, np.ndarray]:
    yy, xx = np.indices((200, 200))
    return {
        "Ruido uniforme": rng.integers(0, 256, (200, 200)),
        "Ruido gaussiano puro": np.clip(rng.normal(128, 40, (200, 200)), 0, 255),
        "Tablero de ajedrez": (yy // 25 + xx // 25) % 2 * 255,
        "Gradiente lineal": np.tile(np.linspace(0, 255, 200), (200, 1)),
        "Imagen negra": np.zeros((200, 200)),
        "Imagen blanca": np.full((200, 200), 255),
        "Gris uniforme": np.full((200, 200), 128),
        "Círculos concéntricos": (np.sin(np.hypot(yy - 100, xx - 100) / 4) > 0) * 255,
        "Franjas horizontales": (yy // 10 % 2) * 255,
        "Texto/rejilla fina": ((yy % 6 == 0) | (xx % 6 == 0)) * 255,
        # E-15 de la Fase II: ruido RGB de alta resolución (antes se clasificaba como RETRABAJO)
        "E-15 Ruido RGB 1200x900": rng.integers(0, 256, (900, 1200, 3)),
    }


def evaluate_vision(model_dir: Path, data_dir: Path | None = None, test_files: list[str] | None = None,
                    confidence_threshold: float = 0.60) -> dict:
    from app.services.vision import VisionService
    svc = VisionService(Path(model_dir) / "vision_model.joblib", confidence_threshold=confidence_threshold)
    out: dict = {"model_version": svc.model_version, "feature_version": svc.feature_version, "sha256": svc.sha256[:12]}

    def run(images: list[tuple[str, Image.Image]], fmt="PNG", **kw) -> dict:
        preds = [svc.predict_bytes(_png(im, fmt, **kw), n) for n, im in images]
        y = [label_of(n) for n, _ in images]
        ok = [p["defect_class"] == t for p, t in zip(preds, y)]
        auto = [o for o, p in zip(ok, preds) if p["decision"] != "REVISION_MANUAL"]
        recall = {c: round(float(np.mean([o for o, t in zip(ok, y) if t == c])), 4) for c in sorted(set(y))}
        return {"n": len(preds), "accuracy": round(float(np.mean(ok)), 4),
                "manual_review_rate": round(1 - len(auto) / len(preds), 4),
                "accuracy_on_auto": round(float(np.mean(auto)), 4) if auto else None,
                "ood_rate": round(float(np.mean([p["out_of_distribution"] for p in preds])), 4),
                "mean_confidence": round(float(np.mean([p["confidence"] for p in preds])), 4),
                "recall_per_class": recall}

    external = [(p.name, Image.open(p).convert("L")) for p in sorted((ROOT / "samples").glob("*.jpg"))]
    out["external_30"] = run(external)

    rng = np.random.default_rng(7)
    ood = {}
    for name, arr in ood_suite(rng).items():
        im = Image.fromarray(np.asarray(arr, dtype=np.uint8))
        r = svc.predict_bytes(_png(im), name)
        ood[name] = {"decision": r["decision"], "ood": r["out_of_distribution"], "flags": r["quality"]["flags"],
                     "class": r["defect_class"], "confidence": r["confidence"]}
    out["ood_suite"] = ood
    out["ood_detection_rate"] = round(float(np.mean([v["decision"] == "REVISION_MANUAL" for v in ood.values()])), 4)

    # Latencia de inferencia (en proceso, sin red): 3 pasadas sobre las 30 externas
    payloads = [_png(im) for _, im in external]
    for b in payloads[:3]:
        svc.predict_bytes(b)
    lat = []
    for _ in range(3):
        for b in payloads:
            t0 = time.perf_counter()
            svc.predict_bytes(b)
            lat.append((time.perf_counter() - t0) * 1000)
    out["latency_ms"] = {"p50": round(float(np.percentile(lat, 50)), 2), "p95": round(float(np.percentile(lat, 95)), 2),
                         "mean": round(float(np.mean(lat)), 2)}

    if data_dir and test_files and Path(data_dir).exists():
        base = [(n, Image.open(Path(data_dir) / n).convert("L")) for n in test_files]
        out["clean_test"] = run(base)
        pert = {}
        for name, fn in PERTURBATIONS.items():
            r = np.random.default_rng(42)  # misma semilla para campeón y candidato
            pert[name] = run([(n, fn(im, r)) for n, im in base])
        pert["JPEG calidad 20"] = run(base, fmt="JPEG", quality=20)
        out["perturbations"] = pert
        accs = [v["accuracy"] for v in pert.values()]
        out["robustness"] = {"min_accuracy": round(min(accs), 4), "mean_accuracy": round(float(np.mean(accs)), 4),
                             "worst_case": min(pert, key=lambda k: pert[k]["accuracy"])}
    return out


def evaluate_failure(model_dir: Path, csv: Path | None = None) -> dict:
    from app.services.failure import FailureService
    svc = FailureService(Path(model_dir) / "failure_model.joblib")
    m = json.loads((Path(model_dir) / "failure_metrics.json").read_text())
    out = {"model_version": svc.model_version, "sha256": svc.sha256[:12],
           **{k: m.get(k) for k in ("test_roc_auc", "test_pr_auc", "test_recall", "test_precision", "test_f1")},
           "recall_by_type": m.get("recall_by_type"), "positives_by_type": m.get("positives_by_type")}
    # Monotonía (E-24): más desgaste no debe bajar la probabilidad de falla
    base = {"type": "L", "air_temperature_k": 300.0, "process_temperature_k": 310.0,
            "rotational_speed_rpm": 1400, "torque_nm": 50.0}
    probs = [r["failure_probability"] for r in svc.predict([{**base, "tool_wear_min": w} for w in range(0, 241, 20)])]
    out["wear_monotonic_violations"] = int(sum(b < a - 0.02 for a, b in zip(probs, probs[1:])))
    rows = [{**base, "tool_wear_min": 100}] * 200
    t0 = time.perf_counter()
    for r in rows[:100]:
        svc.predict([r])
    out["latency_ms_mean"] = round((time.perf_counter() - t0) * 1000 / 100, 2)
    return out
