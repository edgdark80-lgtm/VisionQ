"""Simula tráfico de planta contra la API desplegada (contenedor) para operar el monitoreo.

Escenarios (cada request_id lleva el prefijo del escenario para filtrar en el monitor):
  nominal       (nom-)  imágenes de prueba de NEU-DET + hold-out externo, captura normal.
  iluminacion   (drl-)  las mismas imágenes con lámpara degradada: brillo x1.3 y contraste x0.6.
  sensores      (sen-)  lecturas AI4I del conjunto de prueba, sin alterar.
  sensores_drift(sdr-)  mismas lecturas con descalibración: +4 K en ambas temperaturas.

Revisor humano simulado: confirma o corrige con la etiqueta verdadera (a) toda pieza
enviada a REVISION_MANUAL y (b) una auditoría ciega del 20 % de las decisiones
automáticas, como propone la Fase I para medir la concordancia humano–IA.

Uso:
  python -m mlops.simulate_traffic --base-url http://localhost:8000 --scenario nominal --n 150
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.failure_features import RAW_COLUMNS  # noqa: E402
from mlops.evaluate import label_of  # noqa: E402

PREFIX = {"nominal": "nom", "iluminacion": "drl", "sensores": "sen", "sensores_drift": "sdr"}


def image_set(n: int, models_dir: Path) -> list[tuple[str, Image.Image]]:
    m = json.loads((models_dir / "vision_metrics.json").read_text())
    data = ROOT / "data/neu_det/IMAGES"
    names = m["test_files"][: max(0, n - 30)] if data.exists() else []
    imgs = [(nm, Image.open(data / nm).convert("L")) for nm in names]
    imgs += [(p.name, Image.open(p).convert("L")) for p in sorted((ROOT / "samples").glob("*.jpg"))]
    return imgs[:n]


def lamp_degradation(im: Image.Image) -> Image.Image:
    return ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(1.3)).enhance(0.6)


def to_png(im: Image.Image) -> bytes:
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def run_vision(client: httpx.Client, scenario: str, n: int, models_dir: Path, headers: dict, rng: random.Random) -> dict:
    stats = {"sent": 0, "http_errors": 0, "decisions": {}, "feedback": 0, "correct_auto": 0, "auto": 0}
    for i, (name, im) in enumerate(image_set(n, models_dir)):
        if scenario == "iluminacion":
            im = lamp_degradation(im)
        rid = f"{PREFIX[scenario]}-{i:04d}"
        r = client.post("/api/v1/inspect", files={"file": (name, to_png(im), "image/png")},
                        headers={**headers, "X-Request-ID": rid})
        stats["sent"] += 1
        if r.status_code != 200:
            stats["http_errors"] += 1
            continue
        res = r.json()
        stats["decisions"][res["decision"]] = stats["decisions"].get(res["decision"], 0) + 1
        truth = label_of(name)
        if res["decision"] != "REVISION_MANUAL":
            stats["auto"] += 1
            stats["correct_auto"] += res["defect_class"] == truth
        if res["decision"] == "REVISION_MANUAL" or rng.random() < 0.20:
            fb = client.post("/api/v1/feedback", headers=headers, json={
                "request_id": rid, "reviewer_label": truth, "reviewer": f"rev-sim-{i % 3 + 1}",
                "comment": "revisión de pieza marcada" if res["decision"] == "REVISION_MANUAL" else "auditoría ciega 20 %"})
            stats["feedback"] += fb.status_code == 200
    stats["accuracy_on_auto"] = round(stats["correct_auto"] / stats["auto"], 4) if stats["auto"] else None
    return stats


def run_failure(client: httpx.Client, scenario: str, n: int, headers: dict) -> dict:
    df = pd.read_csv(ROOT / "data/ai4i2020.csv", encoding="utf-8-sig").rename(columns=RAW_COLUMNS)
    df = df.sample(n=n, random_state=11)
    if scenario == "sensores_drift":
        df["air_temperature_k"] += 4.0
        df["process_temperature_k"] += 4.0
    stats = {"sent": 0, "http_errors": 0, "predictions": {}}
    cols = ["type", "air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]
    for i, row in enumerate(df[cols].to_dict(orient="records")):
        row = {k: (float(v) if k != "type" else v) for k, v in row.items()}
        r = client.post("/api/v1/failure/predict", json=row, headers={**headers, "X-Request-ID": f"{PREFIX[scenario]}-{i:04d}"})
        stats["sent"] += 1
        if r.status_code != 200:
            stats["http_errors"] += 1
            continue
        p = r.json()["prediction"]
        stats["predictions"][p] = stats["predictions"].get(p, 0) + 1
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--scenario", choices=list(PREFIX), required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    args = ap.parse_args()
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    rng = random.Random(2026)
    np.random.seed(2026)
    t0 = time.time()
    with httpx.Client(base_url=args.base_url, timeout=30) as client:
        health = client.get("/api/v1/health").json()
        models = client.get("/api/v1/models").json()
        if args.scenario in ("nominal", "iluminacion"):
            stats = run_vision(client, args.scenario, args.n, Path(args.models_dir), headers, rng)
        else:
            stats = run_failure(client, args.scenario, args.n, headers)
        summary = client.get("/api/v1/monitoring/summary").json()
    out = {"scenario": args.scenario, "base_url": args.base_url, "api_version": health["version"],
           "model_versions": {k: (v or {}).get("model_version") for k, v in models.items()},
           "seconds": round(time.time() - t0, 1), "client_stats": stats, "server_summary": summary}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
