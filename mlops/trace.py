"""Reconstrucción de un evento para auditoría (trazabilidad de extremo a extremo).

Dado un request_id, une: evento de inferencia -> corrección del revisor -> versión y
sha256 del modelo -> entrada del registro (models/registry.json) -> run de MLflow
(parámetros, métricas, commit de git, huella de datos) -> reporte de la compuerta.
Responde la pregunta típica de un reporte 8D: «¿por qué se aceptó/rechazó esta pieza
y con qué modelo, entrenado con qué datos y qué código?».

Uso:  python -m mlops.trace --audit reports/runtime/audit.jsonl --request-id drl-0042
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def find(audit: Path, rid: str) -> tuple[dict | None, list[dict]]:
    ev, fb = None, []
    for line in audit.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("request_id") != rid:
            continue
        if e.get("event") == "feedback":
            fb.append(e)
        else:
            ev = e
    return ev, fb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--request-id", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ev, fb = find(Path(args.audit), args.request_id)
    if ev is None:
        print(f"request_id {args.request_id} no encontrado")
        return 1
    kind = "vision" if ev["event"] == "inspection" else "failure"
    reg = json.loads((ROOT / "models/registry.json").read_text())
    entry = next((h for h in reversed(reg[kind]["history"])
                  if h.get("model_version") == ev["model_version"] and h.get("event") in ("promote", "import")), None)
    run = None
    if entry and entry.get("mlflow_run_id"):
        try:
            from mlops.tracking import setup_mlflow
            mlf = setup_mlflow(f"visionq-{kind}")
            r = mlf.get_run(entry["mlflow_run_id"])
            run = {"run_id": r.info.run_id, "run_name": r.info.run_name, "params": r.data.params,
                   "metrics": {k: round(v, 4) for k, v in r.data.metrics.items()},
                   "git_commit": r.data.tags.get("git_commit"), "data_fingerprint": r.data.tags.get("data_fingerprint"),
                   "sha256_tag": r.data.tags.get("sha256")}
        except Exception as exc:  # MLflow no disponible: la traza sigue siendo válida con registry.json
            run = {"error": str(exc)}
    trace = {"request_id": args.request_id, "inference": ev, "human_feedback": fb,
             "model_registry_entry": entry, "mlflow_run": run,
             "sha256_match": bool(entry and entry["sha256"].startswith(ev["model_sha256"]))}
    out = Path(args.out) if args.out else ROOT / "reports/audit" / f"trace_{args.request_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace, indent=2, ensure_ascii=False))
    # Narrativa legible
    print(f"== Traza de auditoría {args.request_id} ==")
    print(f"[1] {ev['ts']}  {ev['event']}  modelo {ev['model_name']} v{ev['model_version']} (sha {ev['model_sha256']})")
    if kind == "vision":
        print(f"    entrada sha256={ev['input_sha256']}  archivo={ev['filename']}  calidad={ev['quality']['flags'] or 'OK'}")
        print(f"    predicción={ev['defect_class']} conf={ev['confidence']}  OOD={ev['out_of_distribution']}  "
              f"decisión={ev['decision']}  motivo: {ev['decision_reason']}")
    else:
        print(f"    entradas={ev['inputs']}")
        print(f"    p(falla)={ev['failure_probability']} umbral={ev['threshold']} -> {ev['prediction']} ({ev['risk_level']})")
    for f in fb:
        print(f"[2] {f['ts']}  revisor {f['reviewer']}: etiqueta={f['reviewer_label']}  concuerda={f['agreed']}  ({f['comment']})")
    if not fb:
        print("[2] sin retroalimentación humana para este evento")
    if entry:
        print(f"[3] registro: {kind} v{entry['registry_version']} ({entry['model_version']})  evento={entry['event']}  "
              f"commit={entry.get('git_commit', '')[:8]}  gate={entry.get('gate_report', '—')}")
        print(f"    sha256 del artefacto coincide con el evento: {trace['sha256_match']}")
    if run and "error" not in run:
        print(f"[4] MLflow run {run['run_name']} ({run['run_id'][:8]}): commit={str(run['git_commit'])[:8]} "
              f"datos={run['data_fingerprint']}  métricas={ {k: v for k, v in list(run['metrics'].items())[:4]} }")
    print(f"Traza guardada en {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
