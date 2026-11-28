"""Entrena el clasificador de defectos superficiales de VisionQ (NEU-DET).

Uso:
    bash training/download_data.sh          # descarga NEU-DET (~260 MB)
    python training/train_vision.py --data-dir data/neu_det/IMAGES
    # Fase III: seguimiento en MLflow y registro en el Model Registry
    python training/train_vision.py --mlflow --register --model-version 3.0-aug2 --out models/candidates/vision_v3

Incluye aumento de datos (ruido, desenfoque, rotación, brillo/contraste,
compresión JPEG y reescalado) para robustez ante variaciones de captura en
planta. La validación cruzada agrupa las copias aumentadas con su imagen
original (StratifiedGroupKFold) para evitar fuga de información.

Salida:
    models/vision_model.joblib   (pipeline + detector de fuera-de-distribución)
    models/vision_metrics.json   (métricas en conjunto de prueba)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.features import FEATURE_VERSION, extract_features, image_quality, load_image_bytes  # noqa: E402

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
SEED = 42
MODEL_VERSION = "3.0-aug2"
CONTRAST_MIN = 0.5  # se sobreescribe con --contrast-min


def augment(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aplica 1-3 transformaciones aleatorias que simulan variación de captura."""
    im = Image.fromarray(gray)
    ops = rng.choice(["noise", "blur", "rot", "flip", "bright", "contrast", "jpeg", "scale"],
                     size=rng.integers(1, 4), replace=False)
    for op in ops:
        if op == "rot":
            im = im.rotate(int(rng.choice([90, 180, 270])))
        elif op == "flip":
            im = im.transpose(Image.FLIP_LEFT_RIGHT if rng.random() < 0.5 else Image.FLIP_TOP_BOTTOM)
        elif op == "blur":
            im = im.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 2.0))))
        elif op == "bright":
            im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(0.7, 1.35)))
        elif op == "contrast":
            im = ImageEnhance.Contrast(im).enhance(float(rng.uniform(CONTRAST_MIN, 1.3)))
        elif op == "scale":
            f = float(rng.uniform(0.45, 0.85))
            w, h = im.size
            im = im.resize((int(w * f), int(h * f)))
            if rng.random() < 0.5:  # recorte parcial para simular otro encuadre
                w, h = im.size
                c = float(rng.uniform(0.7, 1.0))
                cw, ch = int(w * c), int(h * c)
                x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
                im = im.crop((x0, y0, x0 + cw, y0 + ch))
        elif op == "jpeg":
            b = io.BytesIO()
            im.save(b, format="JPEG", quality=int(rng.integers(15, 70)))
            im = Image.open(io.BytesIO(b.getvalue())).convert("L")
        elif op == "noise":
            a = np.asarray(im, dtype=np.float64)
            a = a + rng.normal(0, float(rng.uniform(3, 25)), a.shape)
            im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return np.asarray(im, dtype=np.uint8)


def label_from_name(name: str) -> str:
    for c in CLASSES:
        if name.startswith(c):
            return c
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data/neu_det/IMAGES"))
    ap.add_argument("--out", default=str(ROOT / "models"))
    # Corrección Fase III: antes se llamaba a parse_args() ANTES de declarar --n-aug,
    # por lo que `--n-aug 0` fallaba con "unrecognized arguments" (ver docs/BITACORA.md, B-03).
    ap.add_argument("--n-aug", type=int, default=4, help="copias aumentadas por imagen (0 = sin aumento)")
    ap.add_argument("--feature-version", default=FEATURE_VERSION, help="1.0.0 (v2) o 1.1.0 (v3)")
    ap.add_argument("--contrast-min", type=float, default=0.3, help="factor mínimo del aumento de contraste (v2: 0.5)")
    ap.add_argument("--ood-trees", type=int, default=100, help="árboles del IsolationForest (v2 usaba 200)")
    ap.add_argument("--no-grid", action="store_true", help="omite la búsqueda de hiperparámetros (C=3, gamma=scale)")
    ap.add_argument("--model-version", default=MODEL_VERSION)
    ap.add_argument("--mlflow", action="store_true", help="registra el run en MLflow")
    ap.add_argument("--register", action="store_true", help="registra el modelo en el Model Registry (alias 'candidate')")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    global CONTRAST_MIN
    CONTRAST_MIN = args.contrast_min
    fv = args.feature_version
    rng = np.random.default_rng(SEED)

    files = sorted(p for p in Path(args.data_dir).iterdir() if p.suffix.lower() in {".jpg", ".bmp", ".png"})
    labels = [label_from_name(p.name) for p in files]
    print(f"Imágenes encontradas: {len(files)}")
    f_tr, f_te = train_test_split(files, test_size=0.2, stratify=labels, random_state=SEED)

    t0 = time.time()
    X_tr, y_tr, g_tr = [], [], []
    for gid, p in enumerate(f_tr):
        gray = load_image_bytes(p.read_bytes())
        lab = label_from_name(p.name)
        for k in range(1 + args.n_aug):
            X_tr.append(extract_features(gray if k == 0 else augment(gray, rng), fv))
            y_tr.append(lab)
            g_tr.append(gid)
    X_tr, y_tr, g_tr = np.stack(X_tr), np.array(y_tr), np.array(g_tr)
    X_te = np.stack([extract_features(load_image_bytes(p.read_bytes()), fv) for p in f_te])
    y_te = np.array([label_from_name(p.name) for p in f_te])
    print(f"Entrenamiento: {X_tr.shape} ({len(f_tr)} originales + aumentos); prueba: {X_te.shape}; "
          f"{time.time() - t0:.1f}s")

    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", CalibratedClassifierCV(SVC(kernel="rbf", random_state=SEED),
                                                    method="sigmoid", ensemble=False))])
    param_grid = ({"clf__estimator__C": [3], "clf__estimator__gamma": ["scale"]} if args.no_grid else
                  {"clf__estimator__C": [3, 10, 30], "clf__estimator__gamma": ["scale", 0.001]})
    grid = GridSearchCV(pipe, param_grid,
                        cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED),
                        scoring="f1_macro", n_jobs=-1)
    grid.fit(X_tr, y_tr, groups=g_tr)
    model = grid.best_estimator_
    print("Mejores hiperparámetros:", grid.best_params_, "CV f1_macro:", round(grid.best_score_, 4))

    y_pred = model.predict(X_te)
    proba = model.predict_proba(X_te)
    report = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, y_pred, labels=list(model.classes_))

    # Detector fuera de distribución sobre el espacio escalado
    scaler = model.named_steps["scaler"]
    iso = IsolationForest(n_estimators=args.ood_trees, contamination="auto", random_state=SEED)
    iso.fit(scaler.transform(X_tr))
    tr_scores = iso.score_samples(scaler.transform(X_tr))  # incluye aumentos: capturas degradadas plausibles
    ood_threshold = float(np.percentile(tr_scores, 0.5))  # 99.5 % de entrenamiento queda "dentro"
    # Segundo criterio OOD: máximo |z| por imagen. El IsolationForest no detecta
    # bien entradas degeneradas (p. ej. ruido aleatorio) que disparan unas pocas
    # características a valores extremos; el máximo |z| sí las separa.
    zmax_tr = np.abs(scaler.transform(X_tr)).max(axis=1)
    zmax_threshold = float(np.percentile(zmax_tr, 99.5) * 1.5)
    print(f"max|z| entrenamiento: p50={np.percentile(zmax_tr,50):.2f} p99.5={np.percentile(zmax_tr,99.5):.2f} -> umbral {zmax_threshold:.2f}")

    metrics = {
        "dataset": "NEU-DET (Song & Yan, 2013) - 6 clases, 200x200",
        "model_version": args.model_version, "n_augmented_per_image": args.n_aug,
        "contrast_min": args.contrast_min, "ood_trees": args.ood_trees,
        "n_images": int(len(files)), "n_train_original": int(len(f_tr)),
        "n_train_with_aug": int(len(y_tr)), "n_test": int(len(y_te)),
        "feature_version": fv, "n_features": int(X_tr.shape[1]),
        "best_params": grid.best_params_, "cv_f1_macro": round(float(grid.best_score_), 4),
        "test_accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "test_f1_macro": round(float(f1_score(y_te, y_pred, average="macro")), 4),
        "mean_confidence_test": round(float(proba.max(axis=1).mean()), 4),
        "per_class": {c: {k: round(v, 4) for k, v in report[c].items()} for c in model.classes_},
        "confusion_matrix": {"labels": list(model.classes_), "matrix": cm.tolist()},
        "ood_threshold": ood_threshold,
        "zmax_threshold": zmax_threshold,
        "test_files": [p.name for p in f_te],
    }

    # Perfil de referencia para el monitoreo de deriva (Fase III): distribución de
    # clases predichas, confianza y estadísticos de captura sobre el conjunto de prueba.
    q_te = [image_quality(load_image_bytes(p.read_bytes())) for p in f_te]
    reference = {
        "model_version": args.model_version, "n": int(len(y_te)),
        "predicted_class_dist": {c: round(float(np.mean(y_pred == c)), 4) for c in model.classes_},
        "confidence": [round(float(x), 4) for x in proba.max(axis=1)],
        "mean_intensity": [q["mean_intensity"] for q in q_te],
        "std_intensity": [q["std_intensity"] for q in q_te],
        "dynamic_range": [q["dynamic_range"] for q in q_te],
        "noise_sigma": [q["noise_sigma"] for q in q_te],
    }

    from mlops.tracking import dataset_fingerprint, git_info, sha256_file, write_json
    lineage = {**git_info(), "data_fingerprint": dataset_fingerprint(files)}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_id = None
    mlf = None
    if args.mlflow:
        from mlops.tracking import setup_mlflow
        mlf = setup_mlflow("visionq-vision")
        mlf.start_run(run_name=args.run_name or f"train-{args.model_version}")
        run_id = mlf.active_run().info.run_id
    bundle_path = out / "vision_model.joblib"
    joblib.dump({"pipeline": model, "ood": iso, "ood_threshold": ood_threshold,
                 "zmax_threshold": zmax_threshold, "classes": list(model.classes_), "feature_version": fv,
                 "model_version": args.model_version, "mlflow_run_id": run_id, "lineage": lineage,
                 "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "metrics": {k: metrics[k] for k in ("test_accuracy", "test_f1_macro", "cv_f1_macro")}},
                bundle_path, compress=3)
    metrics["sha256"] = sha256_file(bundle_path)
    metrics["lineage"] = lineage
    metrics["train_seconds"] = round(time.time() - t0, 1)
    write_json(out / "vision_metrics.json", metrics)
    write_json(out / "vision_reference_profile.json", reference)

    if mlf is not None:
        mlf.log_params({"model_version": args.model_version, "feature_version": fv, "n_aug": args.n_aug,
                        "contrast_min": args.contrast_min, "ood_trees": args.ood_trees, "grid": not args.no_grid,
                        "C": grid.best_params_["clf__estimator__C"], "gamma": grid.best_params_["clf__estimator__gamma"],
                        "n_features": int(X_tr.shape[1]), "seed": SEED})
        mlf.log_metrics({"cv_f1_macro": metrics["cv_f1_macro"], "test_accuracy": metrics["test_accuracy"],
                         "test_f1_macro": metrics["test_f1_macro"], "mean_confidence_test": metrics["mean_confidence_test"],
                         "min_class_recall": min(v["recall"] for v in metrics["per_class"].values()),
                         "train_seconds": metrics["train_seconds"]})
        mlf.set_tags({**{k: str(v) for k, v in lineage.items()}, "sha256": metrics["sha256"][:12], "stage": "train"})
        mlf.log_artifact(str(out / "vision_metrics.json"))
        mlf.log_artifact(str(out / "vision_reference_profile.json"))
        from mlops.pyfunc_models import log_bundle
        from mlops.tracking import VISION_MODEL_NAME
        info = log_bundle("vision", bundle_path, VISION_MODEL_NAME if args.register else None)
        if args.register and info.registered_model_version:
            from mlflow import MlflowClient
            c = MlflowClient()
            v = str(info.registered_model_version)
            c.set_registered_model_alias(VISION_MODEL_NAME, "candidate", v)
            c.set_model_version_tag(VISION_MODEL_NAME, v, "model_version", args.model_version)
            c.set_model_version_tag(VISION_MODEL_NAME, v, "sha256", metrics["sha256"][:12])
            print(f"Registrado {VISION_MODEL_NAME} v{v} (alias candidate)")
        mlf.end_run()
    print(json.dumps({k: metrics[k] for k in ("test_accuracy", "test_f1_macro", "cv_f1_macro")}, indent=2))
    print(f"mlflow_run_id={run_id}")


if __name__ == "__main__":
    main()
