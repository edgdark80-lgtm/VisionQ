# Compuerta de calidad — failure (full)

**Resultado: APROBADO ✅** · candidato `2.0-hgb-mono` (sha 87c0bcc52abd)
Commit `de039966`

| Chequeo | Valor | Umbral | Estado |
|---|---|---|---|
| roc_auc | `0.9835` | >= 0.95 | PASS |
| recall | `0.8382` | >= 0.75 | PASS |
| brecha_recall_por_tipo_producto | `{"brecha": 0.0421, "recall": {"L": 0.8421, "M": 0.84, "H": 0.8}, "positivos": {"L": 38, "M": 25, "H": 5}}` | <= 0.15 | PASS |
| monotonia_desgaste | `0` | 0 violaciones | PASS |
| latencia_media | `5.93` | <= 100 ms | PASS |
