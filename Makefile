PYTHON := python

.PHONY: install dev api ui mlflow-server train lint fmt clean db-upgrade db-migrate

# Installation
install:
	pip install -e .

dev:
	pip install -e ".[dev]"

# Services (set PYTHONPATH for src/ layout)
api:
	@echo "Starting FastAPI server..."
	PYTHONPATH=src uvicorn core.api.app:app --host 0.0.0.0 --port 8000 --reload

ui:
	@echo "Starting Streamlit dashboard..."
	PYTHONPATH=src streamlit run frontend/streamlit/app.py --server.port 8501 --server.maxUploadSize=1000

mlflow-server:
	@echo "Starting MLflow UI..."
	mlflow ui --backend-store-uri sqlite:///mlruns.db --host 0.0.0.0 --port 5001

# Training
train:
	@echo "Training model..."
	cd src && python -m train $(ARGS)

# Database
db-upgrade:
	@echo "⬆Applying database migrations..."
	PYTHONPATH=src alembic upgrade head

db-migrate:
	@echo "Creating new database migration..."
	PYTHONPATH=src alembic revision --autogenerate -m "Database changes"

# Code quality
lint:
	@echo "Running linters..."
	ruff check src/ --fix || true
	mypy src/ || true

fmt:
	@echo "Formatting code..."
	black src/ frontend/
	ruff check src/ --fix

clean:
	@echo "Cleaning up..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .mypy_cache .pytest_cache .ruff_cache
	rm -rf artifacts/*.joblib artifacts/*.json