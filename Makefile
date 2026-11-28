IMAGE ?= visionq:3.0.0
PORT ?= 8000

.PHONY: install train test lint build run stop smoke load compose evaluate validate-data gate pipeline monitor mlflow-ui registry

install:            ## Entorno de desarrollo local (incluye MLflow para el pipeline)
	pip install -r requirements-mlops.txt

train:              ## Reentrena ambos modelos con seguimiento en MLflow (candidatos)
	python training/train_failure.py --mlflow --register --out models/candidates/failure
	python training/train_vision.py --mlflow --register --out models/candidates/vision

test:               ## Pruebas automatizadas (pytest)
	pytest -q

lint:
	ruff check app tests scripts training mlops

build:              ## Construye la imagen Docker
	docker build -t $(IMAGE) .

run:                ## Ejecuta el contenedor en segundo plano
	docker run -d --name visionq -p $(PORT):8000 --read-only --tmpfs /tmp $(IMAGE)

stop:
	docker rm -f visionq

smoke:              ## Prueba de humo E2E contra el contenedor
	bash scripts/smoke_test.sh http://localhost:$(PORT)

load:               ## Prueba de carga
	python scripts/load_test.py --base http://localhost:$(PORT)

evaluate:           ## Evaluación de robustez de los modelos
	python scripts/evaluate_models.py

compose:            ## Alternativa con docker compose
	docker compose up --build -d

# ------------------------------------------------------------------ Fase III (MLOps)
validate-data:      ## Validación de datos + huella sha256
	python -m mlops.validate_data

gate:               ## Compuerta de calidad candidato vs. campeón
	python -m mlops.quality_gate --kind vision --candidate models/candidates/vision --champion models --mode full
	python -m mlops.quality_gate --kind failure --candidate models/candidates/failure --champion models

pipeline:           ## Ejecuta localmente las mismas etapas que la CI
	bash mlops/run_pipeline.sh

monitor:            ## Tráfico simulado + reporte de deriva contra el contenedor
	python -m mlops.simulate_traffic --scenario iluminacion --n 150 > reports/runtime/sim_iluminacion.json
	python -m mlops.monitor --audit reports/runtime/audit.jsonl --prefix drl- --name iluminacion

registry:           ## Estado del registro de modelos
	python -m mlops.registry show

mlflow-ui:          ## Interfaz de MLflow en http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
