"""Model Registry de VisionQ: importación, promoción y rollback (GitOps).

El estado deseado de producción vive en Git (models/registry.json + el .joblib
desplegado). MLflow guarda el historial de runs y versiones; los alias
`champion` / `candidate` / `previous-champion` señalan qué versión ocupa cada rol.

Subcomandos:
  import    Registra un artefacto existente (p. ej. el modelo v2 de la Fase II).
  promote   Copia el candidato aprobado a models/, mueve alias y actualiza registry.json.
            Exige el reporte de la compuerta de calidad con "passed": true.
  rollback  Restaura la versión previous-champion (desde models/archive/).
  show      Imprime el estado del registro.

Ejemplos:
  python -m mlops.registry import --kind vision --bundle models/vision_model.joblib --run-name v2-fase2-import
  python -m mlops.registry promote --kind vision --candidate-dir models/candidates/vision_v3 \
         --gate-report reports/gate/vision_gate.json
  python -m mlops.registry rollback --kind vision
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlops.tracking import (  # noqa: E402
    FAILURE_MODEL_NAME,
    VISION_MODEL_NAME,
    git_info,
    setup_mlflow,
    sha256_file,
    write_json,
)

REGISTRY_FILE = ROOT / "models" / "registry.json"
FILES = {"vision": ["vision_model.joblib", "vision_metrics.json", "vision_reference_profile.json"],
         "failure": ["failure_model.joblib", "failure_metrics.json", "failure_reference_profile.json"]}
NAMES = {"vision": VISION_MODEL_NAME, "failure": FAILURE_MODEL_NAME}


def load_registry() -> dict:
    if REGISTRY_FILE.exists():
        return json.loads(REGISTRY_FILE.read_text())
    return {"schema": 1, "vision": {"champion": None, "history": []}, "failure": {"champion": None, "history": []}}


def save_registry(reg: dict) -> None:
    write_json(REGISTRY_FILE, reg)


def _client():
    setup_mlflow("visionq-registry")
    from mlflow import MlflowClient
    return MlflowClient()


def cmd_import(args) -> None:
    import joblib

    from mlops.pyfunc_models import log_bundle
    kind, bundle = args.kind, Path(args.bundle)
    b = joblib.load(bundle)
    metrics = b.get("metrics", {})
    version_label = b.get("model_version", args.model_version)
    mlf = setup_mlflow(f"visionq-{kind}")
    with mlf.start_run(run_name=args.run_name) as run:
        mlf.log_params({"model_version": version_label, "source": "import", "feature_version": b.get("feature_version", "-")})
        mlf.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        mlf.set_tags({**{k: str(v) for k, v in git_info().items()}, "sha256": sha256_file(bundle)[:12],
                      "stage": "import", "note": args.note})
        mfile = bundle.with_name(f"{kind}_metrics.json")
        if mfile.exists():
            mlf.log_artifact(str(mfile))
        info = log_bundle(kind, bundle, NAMES[kind])
        run_id = run.info.run_id
    c = _client()
    v = str(info.registered_model_version)
    c.set_model_version_tag(NAMES[kind], v, "model_version", version_label)
    c.set_model_version_tag(NAMES[kind], v, "sha256", sha256_file(bundle)[:12])
    if args.alias:
        c.set_registered_model_alias(NAMES[kind], args.alias, v)
    reg = load_registry()
    entry = {"registry_version": v, "model_version": version_label, "mlflow_run_id": run_id,
             "sha256": sha256_file(bundle), "metrics": metrics, "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "source": "import", "note": args.note, **git_info()}
    reg[kind]["history"].append({**entry, "event": "import"})
    if args.alias == "champion":
        reg[kind]["champion"] = entry
    save_registry(reg)
    print(f"{NAMES[kind]} v{v} registrado (alias={args.alias}) run={run_id}")


def cmd_promote(args) -> None:
    kind = args.kind
    gate = json.loads(Path(args.gate_report).read_text())
    if not gate.get("passed"):
        print("ERROR: la compuerta de calidad no aprobó al candidato; promoción bloqueada.")
        for f in gate.get("failed_checks", []):
            print("  -", f)
        sys.exit(1)
    cand = Path(args.candidate_dir)
    models = ROOT / "models"
    reg = load_registry()
    prev = reg[kind]["champion"]
    # Archiva el campeón actual para rollback inmediato
    if prev:
        arch = models / "archive" / f"{kind}_{prev['model_version']}"
        arch.mkdir(parents=True, exist_ok=True)
        for f in FILES[kind]:
            if (models / f).exists():
                shutil.copy2(models / f, arch / f)
    for f in FILES[kind]:
        if (cand / f).exists():
            shutil.copy2(cand / f, models / f)
    metrics = json.loads((models / FILES[kind][1]).read_text())
    c = _client()
    mv = c.get_model_version_by_alias(NAMES[kind], "candidate")
    if prev:
        try:  # en CI el store de MLflow es efímero y puede no contener la versión anterior
            c.set_registered_model_alias(NAMES[kind], "previous-champion", prev["registry_version"])
        except Exception as exc:
            print(f"Aviso: no se pudo asignar previous-champion en MLflow ({exc.__class__.__name__}); queda en registry.json")
    c.set_registered_model_alias(NAMES[kind], "champion", mv.version)
    c.delete_registered_model_alias(NAMES[kind], "candidate")
    c.set_model_version_tag(NAMES[kind], mv.version, "gate", "passed")
    entry = {"registry_version": mv.version, "model_version": metrics.get("model_version"),
             "mlflow_run_id": mv.run_id, "sha256": sha256_file(models / FILES[kind][0]),
             "metrics": {k: metrics[k] for k in metrics if (k.startswith("test_") and k != "test_files") or k == "cv_f1_macro"},
             "gate_report": str(Path(args.gate_report).relative_to(ROOT)) if Path(args.gate_report).is_absolute() else args.gate_report,
             "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "approved_by": args.approved_by, **git_info()}
    reg[kind]["previous_champion"] = prev
    reg[kind]["champion"] = entry
    reg[kind]["history"].append({**entry, "event": "promote"})
    save_registry(reg)
    print(f"PROMOVIDO {NAMES[kind]} v{mv.version} ({entry['model_version']}) -> champion; "
          f"previous-champion = {prev['model_version'] if prev else '—'}")


def cmd_reject(args) -> None:
    """Deja constancia de un candidato rechazado por la compuerta (auditoría de decisiones)."""
    gate = json.loads(Path(args.gate_report).read_text())
    reg = load_registry()
    reg[args.kind]["history"].append({
        "event": "rejected", "model_version": gate["candidate"]["model_version"], "sha256_short": gate["candidate"]["sha256"],
        "registry_version": args.registry_version, "failed_checks": gate.get("failed_checks", []),
        "gate_report": args.gate_report, "reason": args.reason, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **git_info()})
    save_registry(reg)
    try:
        c = _client()
        c.set_model_version_tag(NAMES[args.kind], args.registry_version, "gate", "rejected")
    except Exception as exc:
        print(f"Aviso MLflow: {exc.__class__.__name__}")
    print(f"RECHAZO registrado: {args.kind} {gate['candidate']['model_version']} -> {gate.get('failed_checks')}")


def cmd_rollback(args) -> None:
    kind = args.kind
    reg = load_registry()
    prev = reg[kind].get("previous_champion")
    if not prev:
        print("No hay previous_champion registrado")
        sys.exit(1)
    arch = ROOT / "models" / "archive" / f"{kind}_{prev['model_version']}"
    for f in FILES[kind]:
        if (arch / f).exists():
            shutil.copy2(arch / f, ROOT / "models" / f)
    c = _client()
    cur = reg[kind]["champion"]
    c.set_registered_model_alias(NAMES[kind], "champion", prev["registry_version"])
    c.set_registered_model_alias(NAMES[kind], "previous-champion", cur["registry_version"])
    reg[kind]["champion"], reg[kind]["previous_champion"] = prev, cur
    reg[kind]["history"].append({"event": "rollback", "to": prev["model_version"], "from": cur["model_version"],
                                 "reason": args.reason, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **git_info()})
    save_registry(reg)
    print(f"ROLLBACK {NAMES[kind]}: {cur['model_version']} -> {prev['model_version']}")


def cmd_show(args) -> None:
    reg = load_registry()
    for kind in ("vision", "failure"):
        ch = reg[kind]["champion"]
        print(f"{kind:8s} champion: {ch['model_version'] if ch else '—'} "
              f"(registry v{ch['registry_version'] if ch else '-'}, sha {ch['sha256'][:12] if ch else '-'})"
              f"  eventos: {len(reg[kind]['history'])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import")
    p.add_argument("--kind", choices=["vision", "failure"], required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--model-version", default="unknown")
    p.add_argument("--alias", default="champion")
    p.add_argument("--run-name", default="import")
    p.add_argument("--note", default="")
    p = sub.add_parser("promote")
    p.add_argument("--kind", choices=["vision", "failure"], required=True)
    p.add_argument("--candidate-dir", required=True)
    p.add_argument("--gate-report", required=True)
    p.add_argument("--approved-by", default="pipeline")
    p = sub.add_parser("reject")
    p.add_argument("--kind", choices=["vision", "failure"], required=True)
    p.add_argument("--gate-report", required=True)
    p.add_argument("--registry-version", required=True)
    p.add_argument("--reason", default="")
    p = sub.add_parser("rollback")
    p.add_argument("--kind", choices=["vision", "failure"], required=True)
    p.add_argument("--reason", default="")
    sub.add_parser("show")
    args = ap.parse_args()
    {"import": cmd_import, "promote": cmd_promote, "reject": cmd_reject, "rollback": cmd_rollback,
     "show": cmd_show}[args.cmd](args)


if __name__ == "__main__":
    main()
