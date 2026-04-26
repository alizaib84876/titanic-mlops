# MLOps Pipeline — Titanic Survival Prediction

An end-to-end MLOps pipeline using **Apache Airflow 2.9.1** for workflow orchestration and **MLflow 2.13.0** for experiment tracking, built with Docker on Apple Silicon (M4).

---

## Overview

This project implements a 10-task Airflow DAG that automates the full ML lifecycle:

- Data ingestion and validation (with intentional retry demo)
- Parallel feature processing
- Configurable model training (Random Forest or Logistic Regression)
- Automatic experiment tracking via MLflow
- Metric-driven branching: models with accuracy ≥ 0.80 are registered in the MLflow Model Registry

---

## Project Structure

```
titanic_mlops/
├── dags/
│   └── mlops_airflow_mlflow_pipeline.py   # Main DAG file (all 10 tasks)
├── data/
│   └── Titanic-Dataset.csv                # Kaggle Titanic dataset
├── logs/                                  # Airflow task logs
├── Dockerfile                             # Custom Airflow image with MLflow + sklearn
├── docker-compose.yaml                    # 4-service stack
├── requirements.txt                       # Python dependencies
└── README.md
```

---

## Tech Stack

| Tool | Version | Purpose |
|------|---------|---------|
| Apache Airflow | 2.9.1 | DAG orchestration |
| MLflow | 2.13.0 | Experiment tracking & model registry |
| scikit-learn | 1.4.2 | ML model training |
| pandas | 2.1.4 | Data processing |
| PostgreSQL | 13 | Airflow metadata backend |
| Docker | latest | Containerised deployment |

---

## Prerequisites

- Docker Desktop installed and running
- Python 3.10+
- Kaggle Titanic dataset (`Titanic-Dataset.csv`)

---

## Setup & Running

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/titanic-mlops.git
cd titanic-mlops
```

### 2. Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Start all services

```bash
export AIRFLOW_UID=$(id -u)
docker compose up -d
```

Wait ~30 seconds, then open:
- **Airflow UI**: http://localhost:8080 (admin / admin)
- **MLflow UI**: http://localhost:5001

### 4. Copy dataset into container

```bash
docker cp /path/to/Titanic-Dataset.csv titanic_mlops-airflow-scheduler-1:/tmp/titanic.csv
docker cp /path/to/Titanic-Dataset.csv titanic_mlops-airflow-webserver-1:/tmp/titanic.csv
```

### 5. Trigger a DAG run

```bash
# Random Forest
docker exec titanic_mlops-airflow-scheduler-1 airflow dags trigger mlops_airflow_mlflow_pipeline \
  --conf '{"MODEL_TYPE": "random_forest", "N_ESTIMATORS": "200", "MAX_DEPTH": "10"}'

# Logistic Regression
docker exec titanic_mlops-airflow-scheduler-1 airflow dags trigger mlops_airflow_mlflow_pipeline \
  --conf '{"MODEL_TYPE": "logistic_regression", "C_PARAM": "1.0", "MAX_ITER": "200"}'
```

---

## DAG Structure

```
start
  └── data_ingestion
        └── data_validation  (retries=1, intentionally fails on attempt 1)
              └── [handle_missing_values || feature_engineering]  ← parallel
                    └── data_encoding
                          └── model_training
                                └── model_evaluation
                                      └── branch_on_accuracy
                                            ├── (≥ 0.80) → register_model
                                            └── (< 0.80) → reject_model
                                                  └── compare_experiments
                                                        └── end
```

---

## Experiment Results (3 runs with real Titanic dataset)

| Run | Model | Accuracy | Precision | Recall | F1 | Result |
|-----|-------|----------|-----------|--------|----|--------|
| random_forest_044013 | RF (n=200, d=10) | 0.816 | 0.800 | 0.696 | 0.744 | REGISTERED |
| logistic_regression_044007 | LR (C=1.0) | 0.810 | 0.797 | 0.681 | 0.734 | REGISTERED |
| random_forest_043802 | RF (n=100, d=5) | 0.810 | 0.872 | 0.594 | 0.707 | REGISTERED |

All 3 runs exceeded the 0.80 accuracy threshold and were registered in the MLflow Model Registry.

---

## Configuration Options

| Key | Values | Default |
|-----|--------|---------|
| MODEL_TYPE | random_forest, logistic_regression | random_forest |
| N_ESTIMATORS | integer | 100 |
| MAX_DEPTH | integer | 5 |
| C_PARAM | float | 1.0 |
| MAX_ITER | integer | 200 |

---

## Notes

- Port 5000 is used by macOS AirPlay — MLflow runs on port **5001** on the host
- MLflow artifacts are stored in `/tmp/mlartifacts` inside the container (ephemeral)
- To persist MLflow data across restarts, add a named Docker volume for `/tmp`
- Airflow uses LocalExecutor with a single worker (sufficient for M4 Mac development)
