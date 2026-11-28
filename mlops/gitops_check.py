"""Verificación de consistencia GitOps (se ejecuta en CI).

Git es la fuente de verdad del estado deseado. Este chequeo falla si:
  1. el sha256 declarado en models/registry.json no coincide con el artefacto versionado;
  2. un archivo de entorno (deploy/environments/*.yaml) está incompleto o tiene umbrales inválidos;
  3. un entorno declara una versión de modelo que nunca pasó por el registro;
  4. el entorno de producción, cuando apunta a la versión actual del código, no usa el campeón.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.config import Settings  # noqa: E402
from mlops.tracking import sha256_file  # noqa: E402

REQUIRED = {"environment", "image", "tag", "models", "config"}


def main() -> int:
    errors, ok = [], []
    reg = json.loads((ROOT / "models/registry.json").read_text())
    for kind in ("vision", "failure"):
        ch = reg[kind]["champion"]
        real = sha256_file(ROOT / f"models/{kind}_model.joblib")
        (ok if ch and ch["sha256"] == real else errors).append(f"{kind}: sha256 registry ↔ artefacto ({real[:12]})")
    known = {k: {h.get("model_version") for h in reg[k]["history"]} for k in ("vision", "failure")}
    app_version = Settings().app_version
    for env_file in sorted((ROOT / "deploy/environments").glob("*.yaml")):
        env = yaml.safe_load(env_file.read_text())
        missing = REQUIRED - set(env)
        if missing:
            errors.append(f"{env_file.name}: faltan claves {sorted(missing)}")
            continue
        thr = float(env["config"].get("VISIONQ_CONFIDENCE_THRESHOLD", 0.6))
        (ok if 0.5 <= thr <= 0.95 else errors).append(f"{env_file.name}: umbral de confianza {thr}")
        for kind in ("vision", "failure"):
            v = env["models"][kind]["version"]
            (ok if v in known[kind] else errors).append(f"{env_file.name}: {kind} {v} existe en el registro")
        if env["environment"] == "production" and str(env["tag"]).lstrip("v") == app_version:
            for kind in ("vision", "failure"):
                ch = reg[kind]["champion"]["model_version"]
                v = env["models"][kind]["version"]
                (ok if v == ch else errors).append(f"{env_file.name}: {kind} {v} == campeón {ch}")
    for m in ok:
        print(f"[PASS] {m}")
    for m in errors:
        print(f"[FAIL] {m}")
    print(f"GitOps: {'consistente' if not errors else 'INCONSISTENTE'} ({len(ok)} ok, {len(errors)} errores)")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
