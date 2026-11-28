"""Monitoreo de deriva y salud operativa a partir del registro de auditoría.

Compara una ventana de producción (eventos JSONL escritos por la API) contra el
perfil de referencia guardado al entrenar (models/*_reference_profile.json) y
evalúa las reglas de monitoring/alert_rules.yaml.

Uso:
  python -m mlops.monitor --audit reports/runtime/audit.jsonl --prefix nom- --name nominal
  python -m mlops.monitor --audit reports/runtime/audit.jsonl --prefix drl- --name deriva_iluminacion

Salida: reports/monitoring/<name>/{monitoring_report.json, .md, panel.png}
Código de salida: 0 sin alertas críticas, 2 con alertas críticas (el workflow programado
abre un issue con el reporte).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlops.tracking import write_json  # noqa: E402

SENSORS = ["air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]


def psi_numeric(reference: list[float], current: list[float], bins: int = 10) -> float:
    """PSI con cortes en los cuantiles de la referencia (bins equiprobables)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if len(cur) == 0 or len(ref) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0] / len(ref)
    a = np.histogram(cur, edges)[0] / len(cur)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(reference: dict[str, float], current: list[str]) -> float:
    if not current:
        return float("nan")
    cnt = Counter(current)
    cats = set(reference) | set(cnt)
    e = np.clip(np.array([reference.get(c, 0.0) for c in cats]), 1e-4, None)
    a = np.clip(np.array([cnt.get(c, 0) / len(current) for c in cats]), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def load_events(paths: list[Path], prefix: str | None) -> list[dict]:
    ev = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                if prefix is None or str(e.get("request_id", "")).startswith(prefix):
                    ev.append(e)
    return ev


def status_for(value, rule: dict) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "SIN_DATOS"
    if rule.get("lower_is_worse"):
        return "CRITICAL" if value < rule["critical"] else "WARNING" if value < rule["warning"] else "OK"
    return "CRITICAL" if value > rule["critical"] else "WARNING" if value > rule["warning"] else "OK"


def vision_signals(events: list[dict], ref: dict) -> dict:
    vis = [e for e in events if e.get("event") == "inspection"]
    # Concordancia solo sobre decisiones automáticas auditadas a ciegas (B-08)
    fb = [e for e in events if e.get("event") == "feedback" and e.get("agreed") is not None
          and e.get("original_decision") != "REVISION_MANUAL"]
    if not vis:
        return {}
    q = [e["quality"] for e in vis]
    return {
        "n": len(vis),
        "model_versions": dict(Counter(e["model_version"] for e in vis)),
        "psi_mean_intensity": psi_numeric(ref["mean_intensity"], [x["mean_intensity"] for x in q]),
        "psi_dynamic_range": psi_numeric(ref["dynamic_range"], [x.get("dynamic_range", np.nan) for x in q]),
        "psi_noise_sigma": psi_numeric(ref["noise_sigma"], [x.get("noise_sigma", np.nan) for x in q]),
        "psi_confidence": psi_numeric(ref["confidence"], [e["confidence"] for e in vis]),
        "psi_predicted_class": psi_categorical(ref["predicted_class_dist"],
                                               [e["defect_class"] for e in vis if e["decision"] != "REVISION_MANUAL"]),
        "manual_review_rate": round(sum(e["decision"] == "REVISION_MANUAL" for e in vis) / len(vis), 4),
        "ood_rate": round(sum(e["out_of_distribution"] for e in vis) / len(vis), 4),
        "latency_p95_ms": round(float(np.percentile([e["latency_ms"] for e in vis], 95)), 2),
        "human_ai_agreement": round(sum(f["agreed"] for f in fb) / len(fb), 4) if fb else None,
        "n_feedback": len(fb),
        "_series": {"mean_intensity": [x["mean_intensity"] for x in q], "confidence": [e["confidence"] for e in vis]},
    }


def failure_signals(events: list[dict], ref: dict) -> dict:
    fe = [e for e in events if e.get("event") == "failure_prediction"]
    if not fe:
        return {}
    from scipy.stats import ks_2samp
    out = {"n": len(fe), "model_versions": dict(Counter(e["model_version"] for e in fe))}
    for s in SENSORS:
        cur = [e["inputs"][s] for e in fe]
        out[f"psi_{s}"] = psi_numeric(ref["sensors"][s], cur)
        out[f"ks_p_{s}"] = float(ks_2samp(ref["sensors"][s], cur).pvalue)
    out["out_of_range_rate"] = round(sum(bool(e["out_of_training_range"]) for e in fe) / len(fe), 4)
    out["predicted_failure_rate"] = round(sum(e["prediction"] == "FALLA_PROBABLE" for e in fe) / len(fe), 4)
    out["_series"] = {s: [e["inputs"][s] for e in fe] for s in ("air_temperature_k", "process_temperature_k")}
    return out


def evaluate_rules(signals: dict, rules: dict, min_samples: dict | None = None) -> list[dict]:
    min_samples = min_samples or {}
    alerts = []
    for name, rule in rules.items():
        if name not in signals:
            continue
        v = signals[name]
        st = status_for(v, rule)
        if name == "human_ai_agreement":
            enough = signals.get("n_feedback", 0) >= min_samples.get("feedback", 0)
        else:
            enough = signals.get("n", 0) >= min_samples.get("window", 0)
        if not enough and st != "SIN_DATOS":
            st = "MUESTRA_INSUFICIENTE"
        alerts.append({"signal": name, "value": None if v is None else round(float(v), 4), "status": st,
                       "warning": rule["warning"], "critical": rule["critical"], "owner": rule["owner"],
                       "runbook": rule["runbook"]})
    return alerts


def panel(report: dict, ref_v: dict | None, ref_f: dict | None, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    alerts = report["alerts"]
    psi = [a for a in alerts if a["signal"].startswith("psi_")]
    has_series = bool(report.get("vision", {}).get("_series") or report.get("failure", {}).get("_series"))
    fig, axes = plt.subplots(1, 2 if has_series else 1, figsize=(12 if has_series else 7, 4.2))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    colors = {"OK": "#0aac23", "WARNING": "#fbb315", "CRITICAL": "#dc3c3d", "SIN_DATOS": "#9e9e9e",
              "MUESTRA_INSUFICIENTE": "#9e9e9e"}
    names = [a["signal"].replace("psi_", "") for a in psi]
    vals = [0 if a["value"] is None else a["value"] for a in psi]
    ax.barh(names, vals, color=[colors[a["status"]] for a in psi])
    ax.axvline(0.10, ls="--", c="#666666", lw=1)
    ax.axvline(0.25, ls="--", c="#191919", lw=1)
    ax.set_xlabel("PSI vs. referencia de entrenamiento")
    ax.set_title(f"Deriva — escenario «{report['name']}»", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    if has_series:
        ax2 = axes[1]
        if report.get("vision", {}).get("_series") and ref_v:
            ax2.hist(ref_v["mean_intensity"], bins=25, alpha=0.55, density=True, label="referencia (prueba)", color="#9e9e9e")
            ax2.hist(report["vision"]["_series"]["mean_intensity"], bins=25, alpha=0.55, density=True, label="producción", color="#257de0")
            ax2.set_xlabel("Intensidad media de la imagen")
        elif ref_f:
            ax2.hist(ref_f["sensors"]["air_temperature_k"], bins=25, alpha=0.55, density=True,
                     label="referencia (entrenamiento)", color="#9e9e9e")
            ax2.hist(report["failure"]["_series"]["air_temperature_k"], bins=25, alpha=0.55, density=True, label="producción", color="#257de0")
            ax2.set_xlabel("Temperatura del aire [K]")
        ax2.legend(frameon=False, fontsize=9)
        ax2.spines[["top", "right"]].set_visible(False)
        ax2.set_title("Distribución de entrada", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def to_md(rep: dict) -> str:
    icon = {"OK": "🟢", "WARNING": "🟡", "CRITICAL": "🔴", "SIN_DATOS": "⚪", "MUESTRA_INSUFICIENTE": "⚪"}
    lines = [f"# Monitoreo VisionQ — escenario «{rep['name']}»", "",
             f"Eventos analizados: {rep['n_events']} · estado global: **{rep['overall']}**", "",
             "| Señal | Valor | Umbral aviso / crítico | Estado | Dueño | Runbook |", "|---|---|---|---|---|---|"]
    for a in rep["alerts"]:
        lines.append(f"| {a['signal']} | {a['value']} | {a['warning']} / {a['critical']} | {icon[a['status']]} {a['status']} "
                     f"| {a['owner']} | {a['runbook']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", nargs="+", required=True)
    ap.add_argument("--prefix", default=None, help="filtra request_id por prefijo (escenario)")
    ap.add_argument("--name", default="produccion")
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--rules", default=str(ROOT / "monitoring/alert_rules.yaml"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports/monitoring"))
    args = ap.parse_args()
    rules = yaml.safe_load(Path(args.rules).read_text())
    md = Path(args.models_dir)
    ref_v = json.loads((md / "vision_reference_profile.json").read_text()) if (md / "vision_reference_profile.json").exists() else None
    ref_f = json.loads((md / "failure_reference_profile.json").read_text()) if (md / "failure_reference_profile.json").exists() else None
    events = load_events([Path(p) for p in args.audit], args.prefix)
    rep: dict = {"name": args.name, "n_events": len(events), "alerts": []}
    if ref_v:
        rep["vision"] = vision_signals(events, ref_v)
        rep["alerts"] += evaluate_rules(rep["vision"], rules["vision"], rules.get("min_samples"))
    if ref_f:
        rep["failure"] = failure_signals(events, ref_f)
        rep["alerts"] += evaluate_rules(rep["failure"], rules["failure"], rules.get("min_samples"))
    sts = [a["status"] for a in rep["alerts"]]
    rep["overall"] = "CRITICAL" if "CRITICAL" in sts else "WARNING" if "WARNING" in sts else "OK"
    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    panel(rep, ref_v, ref_f, out / "panel.png")
    clean = {k: ({kk: vv for kk, vv in v.items() if kk != "_series"} if isinstance(v, dict) else v) for k, v in rep.items()}
    write_json(out / "monitoring_report.json", clean)
    (out / "monitoring_report.md").write_text(to_md(clean))
    for a in rep["alerts"]:
        print(f"[{a['status']:9s}] {a['signal']:28s} valor={a['value']}  (aviso {a['warning']} / crítico {a['critical']})  -> {a['owner']}")
    rel = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"ESTADO GLOBAL [{args.name}]: {rep['overall']}  ({len(events)} eventos)  -> {rel}")
    return 2 if rep["overall"] == "CRITICAL" else 0


if __name__ == "__main__":
    sys.exit(main())
