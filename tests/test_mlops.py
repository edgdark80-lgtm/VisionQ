"""Pruebas de los componentes de MLOps de la Fase III (no requieren MLflow ni NEU-DET)."""
import json

import numpy as np
import pytest
from conftest import NORMAL_READING, ROOT, sample_files, to_bytes

from app.features import (
    SUPPORTED_FEATURE_VERSIONS,
    estimate_noise_sigma,
    extract_features,
    image_quality,
    normalize_contrast,
)
from mlops.monitor import evaluate_rules, psi_categorical, psi_numeric, status_for


# ---------------------------------------------------------------- features versionadas
def test_feature_versions_same_length():
    g = np.random.default_rng(0).integers(0, 256, (200, 200)).astype(np.uint8)
    lengths = {v: extract_features(g, v).shape[0] for v in SUPPORTED_FEATURE_VERSIONS}
    assert len(set(lengths.values())) == 1


def test_unknown_feature_version_rejected():
    with pytest.raises(ValueError):
        extract_features(np.zeros((200, 200), np.uint8), "9.9.9")


def test_contrast_normalization_invariance():
    """Con 1.1.0 una imagen y su versión de bajo contraste producen features casi iguales."""
    from PIL import Image, ImageEnhance
    p = sample_files()[0]
    im = Image.open(p).convert("L")
    low = ImageEnhance.Contrast(im).enhance(0.5)
    a, b = np.asarray(im), np.asarray(low)
    d10 = np.linalg.norm(extract_features(a, "1.0.0") - extract_features(b, "1.0.0"))
    d11 = np.linalg.norm(extract_features(a, "1.1.0") - extract_features(b, "1.1.0"))
    assert d11 < d10 * 0.5


def test_normalize_contrast_keeps_uniform_images():
    g = np.full((50, 50), 128, np.uint8)
    assert np.array_equal(normalize_contrast(g), g)


def test_noise_flag_on_high_res_rgb_noise():
    """Corrige el hallazgo E-15: ruido de alta resolución debe marcarse antes del reescalado."""
    noise = np.random.default_rng(1).integers(0, 256, (900, 1200)).astype(np.uint8)
    assert estimate_noise_sigma(noise) > 40
    assert "RUIDO_EXCESIVO" in image_quality(noise)["flags"]


def test_noise_flag_not_on_real_samples():
    from PIL import Image
    for p in sample_files():
        q = image_quality(np.asarray(Image.open(p).convert("L")))
        assert "RUIDO_EXCESIVO" not in q["flags"], p.name


# ---------------------------------------------------------------- API: auditoría y feedback
def test_inspection_is_audited_and_traceable(client):
    p = sample_files()[0]
    r = client.post("/api/v1/inspect", files={"file": (p.name, p.read_bytes(), "image/jpeg")},
                    headers={"X-Request-ID": "test-audit-001"})
    assert r.status_code == 200
    body = r.json()
    assert body["request_id"] == "test-audit-001" and body["model_version"]
    ev = client.get("/api/v1/audit/test-audit-001").json()["event"]
    assert ev["model_sha256"] and len(ev["input_sha256"]) == 16
    assert ev["decision"] == body["decision"]


def test_feedback_links_to_prediction(client):
    p = sample_files()[0]
    client.post("/api/v1/inspect", files={"file": (p.name, p.read_bytes(), "image/jpeg")},
                headers={"X-Request-ID": "test-fb-001"})
    pred = client.get("/api/v1/audit/test-fb-001").json()["event"]["defect_class"]
    r = client.post("/api/v1/feedback", json={"request_id": "test-fb-001", "reviewer_label": pred, "reviewer": "qa"})
    assert r.status_code == 200 and r.json()["agreed"] is True
    assert client.get("/api/v1/monitoring/summary").json()["feedback"]["human_ai_agreement"] is not None


def test_feedback_unknown_request_404(client):
    r = client.post("/api/v1/feedback", json={"request_id": "no-existe-xyz", "reviewer_label": "patches"})
    assert r.status_code == 404


def test_failure_prediction_audited(client):
    r = client.post("/api/v1/failure/predict", json=NORMAL_READING, headers={"X-Request-ID": "test-fail-001"})
    assert r.status_code == 200
    ev = client.get("/api/v1/audit/test-fail-001").json()["event"]
    assert ev["inputs"]["torque_nm"] == NORMAL_READING["torque_nm"]


def test_prometheus_metrics_exposed(client):
    client.get("/api/v1/health")
    txt = client.get("/metrics").text
    assert "visionq_requests_total" in txt and "visionq_model_info" in txt
    assert "visionq_request_latency_ms_bucket" in txt


def test_e15_rgb_noise_goes_to_manual_review(client):
    rgb = np.random.default_rng(3).integers(0, 256, (900, 1200, 3)).astype(np.uint8)
    r = client.post("/api/v1/inspect", files={"file": ("ruido.png", to_bytes(rgb), "image/png")}).json()
    assert r["decision"] == "REVISION_MANUAL"


# ---------------------------------------------------------------- monitoreo
def test_psi_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(0, 1, 5000)
    assert psi_numeric(x, x) < 0.01


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    assert psi_numeric(rng.normal(0, 1, 5000), rng.normal(1.0, 1, 2000)) > 0.25


def test_psi_categorical():
    ref = {"a": 0.5, "b": 0.5}
    assert psi_categorical(ref, ["a", "b"] * 50) < 0.01
    assert psi_categorical(ref, ["a"] * 95 + ["b"] * 5) > 0.25


def test_alert_status_both_directions():
    assert status_for(0.3, {"warning": 0.1, "critical": 0.25}) == "CRITICAL"
    assert status_for(0.05, {"warning": 0.1, "critical": 0.25}) == "OK"
    assert status_for(0.85, {"warning": 0.95, "critical": 0.90, "lower_is_worse": True}) == "CRITICAL"
    alerts = evaluate_rules({"ood_rate": 0.03}, {"ood_rate": {"warning": 0.02, "critical": 0.05, "owner": "x", "runbook": "y"}})
    assert alerts[0]["status"] == "WARNING"


def test_small_windows_do_not_alert():
    """B-13: 30 eventos y 4 auditorías no bastan para declarar deriva ni baja concordancia."""
    rules = {"psi_confidence": {"warning": 0.1, "critical": 0.25, "owner": "x", "runbook": "y"},
             "human_ai_agreement": {"warning": 0.95, "critical": 0.90, "lower_is_worse": True, "owner": "x", "runbook": "y"}}
    sig = {"n": 30, "n_feedback": 4, "psi_confidence": 0.9, "human_ai_agreement": 0.75}
    st = {a["signal"]: a["status"] for a in evaluate_rules(sig, rules, {"window": 50, "feedback": 15})}
    assert st == {"psi_confidence": "MUESTRA_INSUFICIENTE", "human_ai_agreement": "MUESTRA_INSUFICIENTE"}
    sig.update(n=200, n_feedback=40)
    st = {a["signal"]: a["status"] for a in evaluate_rules(sig, rules, {"window": 50, "feedback": 15})}
    assert st == {"psi_confidence": "CRITICAL", "human_ai_agreement": "CRITICAL"}


# ---------------------------------------------------------------- versionado / compuerta
def test_data_manifest_matches_ai4i():
    from mlops.tracking import sha256_file
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    assert manifest["ai4i2020.csv"]["sha256"] == sha256_file(ROOT / "data/ai4i2020.csv")


def test_registry_champion_matches_deployed_artifacts():
    """GitOps: el sha256 declarado en registry.json debe ser el del archivo desplegado."""
    from mlops.tracking import sha256_file
    reg = json.loads((ROOT / "models/registry.json").read_text())
    for kind in ("vision", "failure"):
        assert reg[kind]["champion"]["sha256"] == sha256_file(ROOT / f"models/{kind}_model.joblib"), kind


def test_gate_config_thresholds_are_sane():
    import yaml
    cfg = yaml.safe_load((ROOT / "mlops/gate_config.yaml").read_text())
    assert cfg["vision"]["max_latency_p95_ms"] <= 300
    assert 0 < cfg["vision"]["min_robust_accuracy"] <= 1
    assert cfg["failure"]["min_recall"] >= 0.75


def test_rollback_artifact_still_servable():
    """El campeón anterior (features 1.0.0) sigue cargando con el código actual: rollback sin redeploy de código."""
    from app.services.vision import VisionService
    arch = ROOT / "models/archive/vision_2.0-aug/vision_model.joblib"
    if not arch.exists():
        pytest.skip("sin archivo de rollback")
    svc = VisionService(arch, confidence_threshold=0.6)
    assert svc.feature_version == "1.0.0"
    r = svc.predict_bytes(sample_files()[0].read_bytes(), "x.jpg")
    assert r["model_version"] == "2.0-aug"


def test_failure_model_monotonic_in_tool_wear():
    """Hallazgo de Fase III: el RF no era monótono; el campeón 2.0 debe serlo en 100 lecturas reales."""
    import pandas as pd

    from app.failure_features import RAW_COLUMNS
    from app.services.failure import FailureService
    svc = FailureService(ROOT / "models/failure_model.joblib")
    df = pd.read_csv(ROOT / "data/ai4i2020.csv", encoding="utf-8-sig").rename(columns=RAW_COLUMNS).sample(100, random_state=3)
    cols = ["type", "air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm"]
    for row in df[cols].to_dict(orient="records"):
        p = [r["failure_probability"] for r in svc.predict([{**row, "tool_wear_min": w} for w in range(0, 241, 10)])]
        assert all(b >= a - 1e-6 for a, b in zip(p, p[1:])), row
