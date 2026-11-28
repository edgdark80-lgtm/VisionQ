"""Entrena el modelo de predicción de fallas de máquina (AI4I 2020).

Continúa la Actividad 5 (Random Forest como modelo campeón). Aquí se reentrena
de forma reproducible y se selecciona el umbral de decisión sobre un conjunto
de validación (no sobre prueba) para equilibrar precisión y exhaustividad.

Uso:
    python training/train_failure.py --csv data/ai4i2020.csv
    python training/train_failure.py --mlflow --register --out models/candidates/failure_v1.1   # Fase III
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.failure_features import FEATURES, RAW_COLUMNS, build_features  # noqa: E402

SEED = 42
MODEL_VERSION = "2.0-hgb-mono"
SENSORS = ["air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data/ai4i2020.csv"))
    ap.add_argument("--out", default=str(ROOT / "models"))
    ap.add_argument("--model-version", default=MODEL_VERSION)
    ap.add_argument("--algo", choices=["rf", "hgb-mono"], default="hgb-mono",
                    help="rf = Random Forest de la Fase II; hgb-mono = gradient boosting con restricción monótona en desgaste")
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    t0 = time.time()

    df = pd.read_csv(args.csv, encoding="utf-8-sig").rename(columns=RAW_COLUMNS)
    X = build_features(df)
    y = df["Machine failure"].astype(int).values

    # 60 / 20 / 20 estratificado: entrenamiento, validación (umbral), prueba
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    types_te = df.loc[X_te.index, "type"].values
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)

    def make_model():
        if args.algo == "rf":
            return RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2,
                                          class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
        # Fase III: la compuerta detectó que el RF no es monótono en el desgaste de herramienta
        # (la probabilidad podía BAJAR al aumentar el desgaste). Se impone monotonía física (+1)
        # en tool_wear_min y strain_min_nm (= par x desgaste).
        cst = [0] * len(FEATURES)
        cst[FEATURES.index("tool_wear_min")] = 1
        cst[FEATURES.index("strain_min_nm")] = 1
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                                              l2_regularization=1.0, class_weight="balanced", monotonic_cst=cst,
                                              random_state=SEED)

    rf = make_model()
    rf.fit(X_tr, y_tr)

    p_va = rf.predict_proba(X_va)[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = [f1_score(y_va, (p_va >= t).astype(int), zero_division=0) for t in grid]
    thr = float(grid[int(np.argmax(f1s))])

    # Reentrena con train+val y evalúa una única vez en prueba
    rf = make_model()
    rf.fit(pd.concat([X_tr, X_va]), np.concatenate([y_tr, y_va]))
    p_te = rf.predict_proba(X_te)[:, 1]
    y_hat = (p_te >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, y_hat).ravel()

    metrics = {
        "dataset": "AI4I 2020 Predictive Maintenance (Matzka, 2020) - 10 000 registros",
        "positive_rate": round(float(y.mean()), 4),
        "n_train_val": int(len(y_tmp)), "n_test": int(len(y_te)),
        "model": ("RandomForestClassifier(n_estimators=300, class_weight=balanced_subsample)" if args.algo == "rf" else
                  "HistGradientBoostingClassifier(max_iter=400, lr=0.05, class_weight=balanced, monotonic_cst: wear+, strain+)"),
        "decision_threshold": thr, "threshold_selected_on": "validación (máx. F1)",
        "test_roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
        "test_pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
        "test_precision": round(float(precision_score(y_te, y_hat)), 4),
        "test_recall": round(float(recall_score(y_te, y_hat)), 4),
        "test_f1": round(float(f1_score(y_te, y_hat)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "feature_importance": dict(sorted(
            {f: round(float(i), 4) for f, i in zip(FEATURES, permutation_importance(
                rf, X_te, y_te, scoring="average_precision", n_repeats=5, random_state=SEED).importances_mean)}.items(),
            key=lambda kv: -kv[1])),
        "feature_importance_method": "permutación sobre prueba (average precision)",
        "training_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in SENSORS},
        "model_version": args.model_version,
    }
    # Responsible AI: desempeño por subgrupo (variante de producto L/M/H)
    metrics["recall_by_type"] = {
        t: round(float(recall_score(y_te[types_te == t], y_hat[types_te == t], zero_division=0)), 4)
        for t in ("L", "M", "H")}
    metrics["positives_by_type"] = {t: int(y_te[types_te == t].sum()) for t in ("L", "M", "H")}
    reference = {"model_version": args.model_version, "n": int(len(X_tmp)),
                 "sensors": {c: [round(float(v), 3) for v in df.loc[X_tmp.index, c].values] for c in SENSORS},
                 "type_dist": {t: round(float((df.loc[X_tmp.index, "type"] == t).mean()), 4) for t in ("L", "M", "H")},
                 "predicted_failure_rate_test": round(float(y_hat.mean()), 4)}

    from mlops.tracking import dataset_fingerprint, git_info, sha256_file, write_json
    lineage = {**git_info(), "data_fingerprint": dataset_fingerprint([Path(args.csv)])}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_id, mlf = None, None
    if args.mlflow:
        from mlops.tracking import setup_mlflow
        mlf = setup_mlflow("visionq-failure")
        mlf.start_run(run_name=args.run_name or f"train-{args.model_version}")
        run_id = mlf.active_run().info.run_id
    bundle_path = out / "failure_model.joblib"
    joblib.dump({"model": rf, "threshold": thr, "features": FEATURES,
                 "training_ranges": metrics["training_ranges"], "model_version": args.model_version,
                 "mlflow_run_id": run_id, "lineage": lineage,
                 "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "metrics": {k: metrics[k] for k in ("test_roc_auc", "test_pr_auc", "test_f1",
                                                      "test_precision", "test_recall")}},
                bundle_path, compress=3)
    metrics["sha256"] = sha256_file(bundle_path)
    metrics["lineage"] = lineage
    metrics["train_seconds"] = round(time.time() - t0, 1)
    write_json(out / "failure_metrics.json", metrics)
    write_json(out / "failure_reference_profile.json", reference)
    if mlf is not None:
        mlf.log_params({"model_version": args.model_version, "algo": args.algo, "threshold": thr, "seed": SEED,
                        **{k: v for k, v in rf.get_params().items() if k in ("n_estimators", "max_iter", "learning_rate",
                                                                             "min_samples_leaf", "class_weight", "monotonic_cst")}})
        mlf.log_metrics({k: metrics[k] for k in ("test_roc_auc", "test_pr_auc", "test_precision", "test_recall", "test_f1")})
        mlf.log_metrics({f"recall_type_{t}": v for t, v in metrics["recall_by_type"].items()})
        mlf.set_tags({**{k: str(v) for k, v in lineage.items()}, "sha256": metrics["sha256"][:12], "stage": "train"})
        mlf.log_artifact(str(out / "failure_metrics.json"))
        from mlops.pyfunc_models import log_bundle
        from mlops.tracking import FAILURE_MODEL_NAME
        info = log_bundle("failure", bundle_path, FAILURE_MODEL_NAME if args.register else None)
        if args.register and info.registered_model_version:
            from mlflow import MlflowClient
            c = MlflowClient()
            v = str(info.registered_model_version)
            c.set_registered_model_alias(FAILURE_MODEL_NAME, "candidate", v)
            c.set_model_version_tag(FAILURE_MODEL_NAME, v, "model_version", args.model_version)
            print(f"Registrado {FAILURE_MODEL_NAME} v{v} (alias candidate)")
        mlf.end_run()
    print(f"mlflow_run_id={run_id}")
    print(json.dumps({k: v for k, v in metrics.items() if k.startswith("test_") or k == "decision_threshold"}, indent=2))


if __name__ == "__main__":
    main()
