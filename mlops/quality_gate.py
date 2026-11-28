"""Compuerta de calidad: decide si un modelo candidato puede reemplazar al campeón.

Uso:
  python -m mlops.quality_gate --kind vision --candidate models/candidates/vision_v3 --champion models --mode full
  python -m mlops.quality_gate --kind vision --candidate models --mode ci        # CI: valida el modelo desplegado
  python -m mlops.quality_gate --kind failure --candidate models/candidates/failure_v1.1 --champion models

Salida: reports/gate/<kind>_gate.json y .md. Código de salida 1 si algún chequeo falla
(el workflow de CI/CT se detiene y la promoción queda bloqueada).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlops.evaluate import evaluate_failure, evaluate_vision  # noqa: E402
from mlops.tracking import git_info, write_json  # noqa: E402


def check(results: list, name: str, ok: bool, value, threshold, why: str):
    results.append({"check": name, "passed": bool(ok), "value": value, "threshold": threshold, "why": why})


def gate_vision(cand_dir: Path, champ_dir: Path | None, mode: str, cfg: dict) -> dict:
    cm = json.loads((cand_dir / "vision_metrics.json").read_text())
    data_dir = ROOT / "data/neu_det/IMAGES"
    full = mode == "full" and data_dir.exists()
    test_files = cm.get("test_files") if full else None
    cand = evaluate_vision(cand_dir, data_dir if full else None, test_files)
    champ, chm = None, None
    if champ_dir and (champ_dir / "vision_model.joblib").exists() and champ_dir.resolve() != cand_dir.resolve():
        chm = json.loads((champ_dir / "vision_metrics.json").read_text())
        # el campeón se evalúa sobre la MISMA partición de prueba del candidato
        champ = evaluate_vision(champ_dir, data_dir if full else None, test_files)
    r: list = []
    rec = {k: v["recall"] for k, v in cm["per_class"].items()}
    check(r, "f1_macro_prueba", cm["test_f1_macro"] >= cfg["min_test_f1_macro"], cm["test_f1_macro"],
          f">= {cfg['min_test_f1_macro']}", "Desempeño nominal mínimo del clasificador")
    if chm:
        check(r, "sin_regresion_f1", cm["test_f1_macro"] >= chm["test_f1_macro"] - cfg["max_f1_regression"],
              {"candidato": cm["test_f1_macro"], "campeon": chm["test_f1_macro"]},
              f"caída <= {cfg['max_f1_regression']}", "No empeorar al modelo en producción")
    check(r, "recall_minimo_por_clase", min(rec.values()) >= cfg["min_class_recall"], round(min(rec.values()), 4),
          f">= {cfg['min_class_recall']}", "Paridad: ningún tipo de defecto desatendido")
    gap = round(max(rec.values()) - min(rec.values()), 4)
    check(r, "brecha_recall_entre_clases", gap <= cfg["max_class_recall_gap"], gap,
          f"<= {cfg['max_class_recall_gap']}", "Responsible AI: desempeño homogéneo entre clases")
    check(r, "exactitud_holdout_externo", cand["external_30"]["accuracy"] >= cfg["min_external_accuracy"],
          cand["external_30"]["accuracy"], f">= {cfg['min_external_accuracy']}", "Generalización a imágenes no vistas")
    check(r, "deteccion_entradas_ajenas", cand["ood_detection_rate"] >= cfg["min_ood_detection_rate"],
          cand["ood_detection_rate"], f">= {cfg['min_ood_detection_rate']}",
          "Humano en el ciclo ante entradas fuera de dominio (incluye caso E-15)")
    check(r, "latencia_p95", cand["latency_ms"]["p95"] <= cfg["max_latency_p95_ms"], cand["latency_ms"]["p95"],
          f"<= {cfg['max_latency_p95_ms']} ms", "Tiempo de ciclo de la línea (Fase I)")
    if full:
        rob = cand["robustness"]
        check(r, "robustez_peor_perturbacion", rob["min_accuracy"] >= cfg["min_robust_accuracy"],
              {"exactitud": rob["min_accuracy"], "perturbacion": rob["worst_case"]},
              f">= {cfg['min_robust_accuracy']}", "Variación realista de captura en planta")
        if champ:
            check(r, "sin_regresion_robustez_media",
                  rob["mean_accuracy"] >= champ["robustness"]["mean_accuracy"] - cfg["max_robust_mean_regression"],
                  {"candidato": rob["mean_accuracy"], "campeon": champ["robustness"]["mean_accuracy"]},
                  f"caída <= {cfg['max_robust_mean_regression']}", "Robustez global no peor que producción")
        diff = round(abs(cand["clean_test"]["accuracy"] - cm["test_accuracy"]), 4)
        check(r, "reproducibilidad_metricas", diff <= cfg["max_metric_reproduction_diff"], diff,
              f"<= {cfg['max_metric_reproduction_diff']}", "La métrica reportada se reproduce desde los datos")
    return {"candidate": cand, "champion": champ, "checks": r, "mode": "full" if full else "ci"}


def gate_failure(cand_dir: Path, champ_dir: Path | None, cfg: dict) -> dict:
    cand = evaluate_failure(cand_dir)
    champ = None
    if champ_dir and (champ_dir / "failure_model.joblib").exists() and champ_dir.resolve() != cand_dir.resolve():
        champ = evaluate_failure(champ_dir)
    r: list = []
    check(r, "roc_auc", cand["test_roc_auc"] >= cfg["min_roc_auc"], cand["test_roc_auc"], f">= {cfg['min_roc_auc']}",
          "Capacidad de discriminación")
    check(r, "recall", cand["test_recall"] >= cfg["min_recall"], cand["test_recall"], f">= {cfg['min_recall']}",
          "Fallas no detectadas = paros no planeados")
    if champ:
        check(r, "sin_regresion_pr_auc", cand["test_pr_auc"] >= champ["test_pr_auc"] - cfg["max_pr_auc_regression"],
              {"candidato": cand["test_pr_auc"], "campeon": champ["test_pr_auc"]}, f"caída <= {cfg['max_pr_auc_regression']}",
              "No empeorar al modelo en producción")
    if cand.get("recall_by_type"):
        groups = {t: v for t, v in cand["recall_by_type"].items()
                  if cand["positives_by_type"][t] >= cfg["min_positives_for_group_check"]}
        gap = round(max(groups.values()) - min(groups.values()), 4) if len(groups) > 1 else 0.0
        check(r, "brecha_recall_por_tipo_producto", gap <= cfg["max_recall_gap_by_type"],
              {"brecha": gap, "recall": cand["recall_by_type"], "positivos": cand["positives_by_type"]},
              f"<= {cfg['max_recall_gap_by_type']}", "Responsible AI: desempeño comparable entre variantes L/M/H")
    check(r, "monotonia_desgaste", cand["wear_monotonic_violations"] <= cfg["max_wear_monotonic_violations"],
          cand["wear_monotonic_violations"], "0 violaciones", "Coherencia física (caso E-24)")
    check(r, "latencia_media", cand["latency_ms_mean"] <= cfg["max_latency_ms"], cand["latency_ms_mean"],
          f"<= {cfg['max_latency_ms']} ms", "Respuesta en línea")
    return {"candidate": cand, "champion": champ, "checks": r, "mode": "full"}


def to_markdown(rep: dict) -> str:
    lines = [f"# Compuerta de calidad — {rep['kind']} ({rep['mode']})", "",
             f"**Resultado: {'APROBADO ✅' if rep['passed'] else 'RECHAZADO ❌'}** · candidato "
             f"`{rep['candidate']['model_version']}` (sha {rep['candidate']['sha256']})"
             + (f" vs. campeón `{rep['champion']['model_version']}`" if rep.get("champion") else ""),
             f"Commit `{rep['git_commit'][:8]}`", "", "| Chequeo | Valor | Umbral | Estado |", "|---|---|---|---|"]
    for c in rep["checks"]:
        lines.append(f"| {c['check']} | `{json.dumps(c['value'], ensure_ascii=False)}` | {c['threshold']} | "
                     f"{'PASS' if c['passed'] else '**FAIL**'} |")
    if rep["candidate"].get("perturbations"):
        lines += ["", "## Robustez por perturbación (exactitud)", "", "| Perturbación | Campeón | Candidato |", "|---|---|---|"]
        ch = (rep.get("champion") or {}).get("perturbations", {})
        for k, v in rep["candidate"]["perturbations"].items():
            lines.append(f"| {k} | {ch.get(k, {}).get('accuracy', '—')} | {v['accuracy']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["vision", "failure"], required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--champion", default=None)
    ap.add_argument("--mode", choices=["full", "ci"], default="full")
    ap.add_argument("--config", default=str(ROOT / "mlops/gate_config.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--mlflow", action="store_true", help="registra el resultado como run en MLflow")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())[args.kind]
    cand_dir = Path(args.candidate)
    champ_dir = Path(args.champion) if args.champion else None
    res = gate_vision(cand_dir, champ_dir, args.mode, cfg) if args.kind == "vision" else gate_failure(cand_dir, champ_dir, cfg)
    failed = [c["check"] for c in res["checks"] if not c["passed"]]
    rep = {"kind": args.kind, "passed": not failed, "failed_checks": failed, **git_info(), **res, "config": cfg}
    out = Path(args.out) if args.out else ROOT / "reports/gate" / f"{args.kind}_gate.json"
    write_json(out, rep)
    out.with_suffix(".md").write_text(to_markdown(rep))
    for c in res["checks"]:
        val = json.dumps(c["value"], ensure_ascii=False)[:80]
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']:34s} valor={val}  umbral {c['threshold']}")
    rel = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    n = len(res["checks"])
    print(f"COMPUERTA {'APROBADA' if rep['passed'] else 'RECHAZADA'}: {n - len(failed)}/{n} chequeos  -> {rel}")
    if args.mlflow:
        from mlops.tracking import setup_mlflow
        mlf = setup_mlflow(f"visionq-{args.kind}")
        with mlf.start_run(run_name=f"gate-{res['candidate']['model_version']}"):
            mlf.set_tags({"stage": "quality_gate", "gate_passed": str(rep["passed"]), **{k: str(v) for k, v in git_info().items()}})
            mlf.log_param("candidate_version", res["candidate"]["model_version"])
            mlf.log_metric("gate_passed", int(rep["passed"]))
            mlf.log_metric("checks_failed", len(failed))
            c = res["candidate"]
            if args.kind == "vision":
                mlf.log_metrics({"external_accuracy": c["external_30"]["accuracy"], "ood_detection_rate": c["ood_detection_rate"],
                                 "latency_p95_ms": c["latency_ms"]["p95"]})
                if c.get("robustness"):
                    mlf.log_metrics({"robust_min_accuracy": c["robustness"]["min_accuracy"],
                                     "robust_mean_accuracy": c["robustness"]["mean_accuracy"]})
            mlf.log_artifact(str(out))
            mlf.log_artifact(str(out.with_suffix(".md")))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
