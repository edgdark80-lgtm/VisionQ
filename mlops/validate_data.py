"""Validación automática de datos (compuerta previa al entrenamiento y a la CI).

AI4I 2020 (siempre disponible en data/):
  esquema y tipos, nulos, rangos físicos, unicidad de UDI, coherencia física
  (T_proceso >= T_aire), tasa de positivos esperada y coherencia entre la etiqueta
  global y los modos de falla. Además verifica la huella sha256 contra
  data/manifest.json: si el archivo cambia sin actualizar el manifiesto, falla.

NEU-DET (opcional, se descarga con training/download_data.sh):
  conteo por clase, decodificación, tamaño 200x200, escala de grises, duplicados
  exactos por hash y ausencia de fuga entre entrenamiento y validación externa.

Salida: reports/data_validation.json. Código de salida 1 si algún chequeo crítico falla.
Uso:  python -m mlops.validate_data [--update-manifest]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlops.tracking import sha256_file, write_json  # noqa: E402

AI4I = ROOT / "data" / "ai4i2020.csv"
NEU = ROOT / "data" / "neu_det"
MANIFEST = ROOT / "data" / "manifest.json"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

AI4I_SCHEMA = {
    "UDI": "int", "Product ID": "str", "Type": "str", "Air temperature [K]": "float",
    "Process temperature [K]": "float", "Rotational speed [rpm]": "int", "Torque [Nm]": "float",
    "Tool wear [min]": "int", "Machine failure": "int", "TWF": "int", "HDF": "int", "PWF": "int",
    "OSF": "int", "RNF": "int",
}
AI4I_RANGES = {  # rangos físicos plausibles (más amplios que los observados)
    "Air temperature [K]": (290, 310), "Process temperature [K]": (300, 320),
    "Rotational speed [rpm]": (1000, 3000), "Torque [Nm]": (0, 100), "Tool wear [min]": (0, 300),
}


class Report:
    def __init__(self):
        self.checks: list[dict] = []

    def add(self, dataset: str, name: str, ok: bool, detail, severity: str = "critical"):
        self.checks.append({"dataset": dataset, "check": name, "passed": bool(ok),
                            "severity": severity if not ok else "ok", "detail": detail})

    @property
    def critical_failures(self):
        return [c for c in self.checks if not c["passed"] and c["severity"] == "critical"]


def validate_ai4i(rep: Report, manifest: dict) -> dict:
    df = pd.read_csv(AI4I, encoding="utf-8-sig")
    missing = [c for c in AI4I_SCHEMA if c not in df.columns]
    rep.add("ai4i", "columnas_esperadas", not missing, {"faltantes": missing})
    if missing:
        return {}
    bad_types = []
    for c, t in AI4I_SCHEMA.items():
        if t in ("int", "float") and not pd.api.types.is_numeric_dtype(df[c]):
            bad_types.append(c)
    rep.add("ai4i", "tipos_numericos", not bad_types, {"columnas": bad_types})
    nulls = int(df.isna().sum().sum())
    rep.add("ai4i", "sin_nulos", nulls == 0, {"nulos": nulls})
    rep.add("ai4i", "udi_unico", df["UDI"].is_unique, {"duplicados": int(df["UDI"].duplicated().sum())})
    rep.add("ai4i", "tipo_en_LMH", set(df["Type"].unique()) <= {"L", "M", "H"},
            {"valores": sorted(map(str, df["Type"].unique()))})
    out_of_range = {c: int((~df[c].between(lo, hi)).sum()) for c, (lo, hi) in AI4I_RANGES.items()}
    rep.add("ai4i", "rangos_fisicos", sum(out_of_range.values()) == 0, out_of_range)
    incoh = int((df["Process temperature [K]"] < df["Air temperature [K]"]).sum())
    rep.add("ai4i", "coherencia_T_proceso>=T_aire", incoh == 0, {"filas": incoh})
    rate = float(df["Machine failure"].mean())
    rep.add("ai4i", "tasa_positivos_2-5%", 0.02 <= rate <= 0.05, {"tasa": round(rate, 4)})
    any_mode = df[["TWF", "HDF", "PWF", "OSF", "RNF"]].max(axis=1)
    fail_no_mode = int(((df["Machine failure"] == 1) & (any_mode == 0)).sum())
    mode_no_fail = int(((df["Machine failure"] == 0) & (any_mode == 1)).sum())
    # Inconsistencia conocida del dataset (Matzka, 2020): se reporta como advertencia, no bloquea.
    rep.add("ai4i", "coherencia_etiqueta_vs_modos", fail_no_mode + mode_no_fail == 0,
            {"falla_sin_modo": fail_no_mode, "modo_sin_falla": mode_no_fail,
             "nota": "inconsistencia documentada del dataset; se conserva la etiqueta global"}, severity="warning")
    sha = sha256_file(AI4I)
    expected = manifest.get("ai4i2020.csv", {}).get("sha256")
    rep.add("ai4i", "huella_coincide_con_manifest", expected in (None, sha),
            {"sha256": sha[:16], "esperado": (expected or "sin manifest")[:16]})
    return {"ai4i2020.csv": {"sha256": sha, "rows": int(len(df)), "positive_rate": round(rate, 4)}}


def validate_neu(rep: Report, manifest: dict) -> dict:
    from PIL import Image
    imgs = sorted((NEU / "IMAGES").glob("*.jpg"))
    ext = sorted((NEU / "Validation_Images").glob("*.jpg"))
    # La copia pública separa 5 imágenes por clase en Validation_Images (hold-out externo):
    # 295 + 5 = 300 por clase, como el NEU-DET original (corrección tras la 1.ª ejecución, B-05).
    counts = Counter(next((c for c in CLASSES if p.name.startswith(c)), "desconocida") for p in imgs + ext)
    rep.add("neu_det", "300_imagenes_por_clase", all(counts.get(c, 0) == 300 for c in CLASSES) and
            "desconocida" not in counts, dict(counts))
    ext_counts = Counter(next((c for c in CLASSES if p.name.startswith(c)), "?") for p in ext)
    rep.add("neu_det", "holdout_externo_balanceado", len(set(ext_counts.values())) == 1, dict(ext_counts), severity="warning")
    bad, sizes, modes, hashes = [], Counter(), Counter(), {}
    for p in imgs + ext:
        try:
            with Image.open(p) as im:
                im.load()
                sizes[im.size] += 1
                if im.mode == "RGB":  # JPEG guardado en RGB: válido si los 3 canales son iguales (gris real)
                    a = np.asarray(im, dtype=np.int16)
                    gray_equiv = int(np.abs(a[..., 0] - a[..., 1]).max()) <= 2 and int(np.abs(a[..., 1] - a[..., 2]).max()) <= 2
                    modes["RGB_gris" if gray_equiv else "RGB_color"] += 1
                else:
                    modes[im.mode] += 1
        except Exception:
            bad.append(p.name)
        hashes.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), []).append(p.name)
    rep.add("neu_det", "imagenes_decodificables", not bad, {"corruptas": bad[:10]})
    rep.add("neu_det", "tamano_200x200", set(sizes) == {(200, 200)}, {str(k): v for k, v in sizes.items()})
    rep.add("neu_det", "contenido_en_escala_de_grises", set(modes) <= {"L", "RGB_gris"}, dict(modes))
    dups = [v for v in hashes.values() if len(v) > 1]
    train_names = {p.name for p in imgs}
    leak = [v for v in dups if any(n in train_names for n in v) and any(n not in train_names for n in v)]
    rep.add("neu_det", "sin_duplicados_exactos", not [d for d in dups if d not in leak],
            {"grupos": len(dups), "ejemplos": dups[:3]}, severity="warning")
    rep.add("neu_det", "sin_fuga_entrenamiento_vs_externa", not leak,
            {"pares": leak[:5], "nota": "Validation_Images comparte nombres con IMAGES; se verifica por contenido"})
    fp = hashlib.sha256("".join(sorted(hashes)).encode()).hexdigest()
    return {"neu_det": {"fingerprint": fp, "n_images": len(imgs), "n_external": len(ext)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-manifest", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "reports" / "data_validation.json"))
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    if args.update_manifest:  # recalcula la huella: es un cambio de datos consciente y revisable en el PR
        manifest = {}
    rep = Report()
    new_manifest = validate_ai4i(rep, manifest)
    if (NEU / "IMAGES").exists():
        new_manifest.update(validate_neu(rep, manifest))
    else:
        rep.add("neu_det", "dataset_presente", True, "NEU-DET no descargado: se omiten chequeos de imágenes", "info")
    if args.update_manifest or not MANIFEST.exists():
        merged = {**manifest, **new_manifest}
        write_json(MANIFEST, merged)
        print(f"Manifest actualizado: {MANIFEST.relative_to(ROOT)}")
    summary = {"passed": not rep.critical_failures, "n_checks": len(rep.checks),
               "n_failed_critical": len(rep.critical_failures),
               "n_warnings": sum(c["severity"] == "warning" for c in rep.checks), "checks": rep.checks}
    write_json(Path(args.out), summary)
    for c in rep.checks:
        tag = "PASS" if c["passed"] else ("WARN" if c["severity"] == "warning" else "FAIL")
        print(f"[{tag}] {c['dataset']:8s} {c['check']:38s} {json.dumps(c['detail'], ensure_ascii=False)[:90]}")
    print(f"Resultado: {'APROBADO' if summary['passed'] else 'RECHAZADO'} "
          f"({summary['n_checks']} chequeos, {summary['n_failed_critical']} críticos fallidos, {summary['n_warnings']} advertencias)")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
