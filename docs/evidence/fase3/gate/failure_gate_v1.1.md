# Compuerta de calidad — failure (full)

**Resultado: RECHAZADO ❌** · candidato `1.1-rf` (sha 6a97012203d4) vs. campeón `1.0-rf`
Commit `85eacfaa`

| Chequeo | Valor | Umbral | Estado |
|---|---|---|---|
| roc_auc | `0.9839` | >= 0.95 | PASS |
| recall | `0.8382` | >= 0.75 | PASS |
| sin_regresion_pr_auc | `{"candidato": 0.8748, "campeon": 0.8748}` | caída <= 0.01 | PASS |
| brecha_recall_por_tipo_producto | `{"brecha": 0.0421, "recall": {"L": 0.8421, "M": 0.84, "H": 0.8}, "positivos": {"L": 38, "M": 25, "H": 5}}` | <= 0.15 | PASS |
| monotonia_desgaste | `1` | 0 violaciones | **FAIL** |
| latencia_media | `15.89` | <= 100 ms | PASS |
