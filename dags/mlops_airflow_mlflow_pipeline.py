import os
import logging
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.dummy import DummyOperator

DATASET_PATH = "/tmp/titanic.csv"
MLFLOW_TRACKING_URI = "http://mlflow:5000"
EXPERIMENT_NAME = "Titanic_Survival_Prediction"
ACCURACY_THRESHOLD = 0.80

default_args = {
    "owner": "mlops_student",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
}

def get_conf(context, key, default):
    conf = context["dag_run"].conf or {}
    return conf.get(key, default)

def data_ingestion(**context):
    logging.info("=== TASK 2: Data Ingestion ===")
    if not os.path.exists(DATASET_PATH):
        logging.warning("titanic.csv not found - generating sample data")
        np.random.seed(42)
        n = 200
        df = pd.DataFrame({
            "PassengerId": range(1, n+1),
            "Survived": np.random.randint(0, 2, n),
            "Pclass": np.random.choice([1,2,3], n),
            "Name": [f"Passenger_{i}" for i in range(n)],
            "Sex": np.random.choice(["male","female"], n),
            "Age": np.where(np.random.rand(n)<0.2, np.nan, np.random.randint(1,80,n).astype(float)),
            "SibSp": np.random.randint(0, 4, n),
            "Parch": np.random.randint(0, 3, n),
            "Ticket": [f"T{i}" for i in range(n)],
            "Fare": np.random.uniform(5, 300, n),
            "Cabin": np.where(np.random.rand(n)<0.7, np.nan, "C123"),
            "Embarked": np.where(np.random.rand(n)<0.05, np.nan, np.random.choice(["S","C","Q"], n)),
        })
        df.to_csv(DATASET_PATH, index=False)
    df = pd.read_csv(DATASET_PATH)
    logging.info("Dataset shape: %s", df.shape)
    logging.info("Missing values:\n%s", df.isnull().sum().to_string())
    context["ti"].xcom_push(key="dataset_path", value=DATASET_PATH)
    context["ti"].xcom_push(key="dataset_shape", value=list(df.shape))

def data_validation(**context):
    logging.info("=== TASK 3: Data Validation ===")
    try_number = context["ti"].try_number
    logging.info("Validation try_number: %d", try_number)
    if try_number == 1:
        raise RuntimeError("Intentional failure on attempt 1 - demonstrating retry behavior")
    dataset_path = context["ti"].xcom_pull(key="dataset_path", task_ids="data_ingestion")
    df = pd.read_csv(dataset_path)
    age_pct = df["Age"].isnull().mean() * 100
    emb_pct = df["Embarked"].isnull().mean() * 100
    logging.info("Age missing: %.2f%%", age_pct)
    logging.info("Embarked missing: %.2f%%", emb_pct)
    if age_pct > 30:
        raise ValueError(f"Age missing {age_pct:.1f}% > 30%!")
    if emb_pct > 30:
        raise ValueError(f"Embarked missing {emb_pct:.1f}% > 30%!")
    logging.info("Validation passed on try_number %d", try_number)

def handle_missing_values(**context):
    logging.info("=== TASK 4a: Handle Missing Values ===")
    dataset_path = context["ti"].xcom_pull(key="dataset_path", task_ids="data_ingestion")
    df = pd.read_csv(dataset_path)
    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
    df["Fare"].fillna(df["Fare"].median(), inplace=True)
    out_path = "/tmp/titanic_imputed.csv"
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="imputed_path", value=out_path)

def feature_engineering(**context):
    logging.info("=== TASK 4b: Feature Engineering ===")
    dataset_path = context["ti"].xcom_pull(key="dataset_path", task_ids="data_ingestion")
    df = pd.read_csv(dataset_path)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    out_path = "/tmp/titanic_features.csv"
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="features_path", value=out_path)

def data_encoding(**context):
    logging.info("=== TASK 5: Data Encoding ===")
    imputed_path = context["ti"].xcom_pull(key="imputed_path", task_ids="handle_missing_values")
    features_path = context["ti"].xcom_pull(key="features_path", task_ids="feature_engineering")
    df = pd.read_csv(imputed_path)
    df_feat = pd.read_csv(features_path)[["PassengerId","FamilySize","IsAlone"]]
    df = df.merge(df_feat, on="PassengerId", how="left")
    le = LabelEncoder()
    df["Sex"] = le.fit_transform(df["Sex"])
    df["Embarked"] = le.fit_transform(df["Embarked"].astype(str))
    df.drop(columns=[c for c in ["Name","Ticket","Cabin","PassengerId"] if c in df.columns], inplace=True)
    out_path = "/tmp/titanic_encoded.csv"
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="encoded_path", value=out_path)

def model_training(**context):
    logging.info("=== TASK 6: Model Training ===")
    import pickle
    model_type   = get_conf(context, "MODEL_TYPE", "random_forest")
    n_estimators = int(get_conf(context, "N_ESTIMATORS", 100))
    max_depth    = int(get_conf(context, "MAX_DEPTH", 5))
    c_param      = float(get_conf(context, "C_PARAM", 1.0))
    max_iter     = int(get_conf(context, "MAX_ITER", 200))
    logging.info("Model config: type=%s", model_type)

    encoded_path = context["ti"].xcom_pull(key="encoded_path", task_ids="data_encoding")
    df = pd.read_csv(encoded_path)
    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"{model_type}_{datetime.now().strftime('%H%M%S')}") as run:
        run_id = run.info.run_id
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("dataset_size", len(df))
        if model_type == "random_forest":
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth)
            model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        else:
            mlflow.log_param("C", c_param)
            mlflow.log_param("max_iter", max_iter)
            model = LogisticRegression(C=c_param, max_iter=max_iter, random_state=42)
        model.fit(X_train, y_train)
        mlflow.sklearn.log_model(model, "model")
        model_path = "/tmp/titanic_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        test_df = X_test.copy()
        test_df["Survived"] = y_test.values
        test_df.to_csv("/tmp/titanic_test.csv", index=False)
        context["ti"].xcom_push(key="run_id", value=run_id)
        context["ti"].xcom_push(key="model_path", value=model_path)
        context["ti"].xcom_push(key="model_type", value=model_type)
    logging.info("Training complete. Run ID: %s", run_id)

def model_evaluation(**context):
    logging.info("=== TASK 7: Model Evaluation ===")
    import pickle
    model_path = context["ti"].xcom_pull(key="model_path", task_ids="model_training")
    run_id = context["ti"].xcom_pull(key="run_id", task_ids="model_training")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    test_df = pd.read_csv("/tmp/titanic_test.csv")
    X_test = test_df.drop(columns=["Survived"])
    y_test = test_df["Survived"]
    y_pred = model.predict(X_test)
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    logging.info("Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f", accuracy, precision, recall, f1)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("accuracy",  accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall",    recall)
        mlflow.log_metric("f1_score",  f1)
    context["ti"].xcom_push(key="accuracy", value=accuracy)

def branch_on_accuracy(**context):
    accuracy = context["ti"].xcom_pull(key="accuracy", task_ids="model_evaluation")
    logging.info("Accuracy=%.4f, threshold=%.2f", accuracy, ACCURACY_THRESHOLD)
    return "register_model" if accuracy >= ACCURACY_THRESHOLD else "reject_model"

def register_model(**context):
    logging.info("=== TASK 9a: Model Registration ===")
    run_id   = context["ti"].xcom_pull(key="run_id",   task_ids="model_training")
    accuracy = context["ti"].xcom_pull(key="accuracy", task_ids="model_evaluation")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    model_uri  = f"runs:/{run_id}/model"
    model_name = "TitanicSurvivalModel"
    result  = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = result.version
    client.update_model_version(name=model_name, version=version,
                                description=f"Accuracy={accuracy:.4f} run_id={run_id}")
    client.transition_model_version_stage(name=model_name, version=version, stage="Staging")
    logging.info("Model registered: %s v%s -> Staging", model_name, version)

def reject_model(**context):
    logging.info("=== TASK 9b: Model Rejection ===")
    run_id   = context["ti"].xcom_pull(key="run_id",   task_ids="model_training")
    accuracy = context["ti"].xcom_pull(key="accuracy", task_ids="model_evaluation")
    reason = f"Rejected: accuracy={accuracy:.4f} < threshold={ACCURACY_THRESHOLD}"
    logging.warning(reason)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("rejection_reason", reason)
        mlflow.set_tag("model_status", "REJECTED")

def compare_experiments(**context):
    logging.info("=== TASK 10: Experiment Comparison ===")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        logging.warning("Experiment not found yet.")
        return
    runs = client.search_runs(experiment_ids=[experiment.experiment_id], order_by=["metrics.accuracy DESC"])
    logging.info("Total runs: %d", len(runs))
    for r in runs:
        logging.info("Run %s | model=%s | accuracy=%s", r.info.run_id[:8],
                     r.data.params.get("model_type","N/A"),
                     r.data.metrics.get("accuracy","N/A"))

with DAG(
    dag_id="mlops_airflow_mlflow_pipeline",
    default_args=default_args,
    description="Titanic survival ML pipeline",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops","titanic","mlflow"],
) as dag:

    start = DummyOperator(task_id="start")
    t_ingest = PythonOperator(task_id="data_ingestion", python_callable=data_ingestion)
    t_validate = PythonOperator(task_id="data_validation", python_callable=data_validation,
                                retries=2, retry_delay=timedelta(seconds=10))
    t_missing  = PythonOperator(task_id="handle_missing_values", python_callable=handle_missing_values)
    t_features = PythonOperator(task_id="feature_engineering",   python_callable=feature_engineering)
    t_encode   = PythonOperator(task_id="data_encoding",   python_callable=data_encoding)
    t_train    = PythonOperator(task_id="model_training",  python_callable=model_training)
    t_evaluate = PythonOperator(task_id="model_evaluation",python_callable=model_evaluation)
    t_branch   = BranchPythonOperator(task_id="branch_on_accuracy", python_callable=branch_on_accuracy)
    t_register = PythonOperator(task_id="register_model", python_callable=register_model)
    t_reject   = PythonOperator(task_id="reject_model",   python_callable=reject_model)
    t_compare  = PythonOperator(task_id="compare_experiments", python_callable=compare_experiments,
                                trigger_rule="none_failed_min_one_success")
    end = DummyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    start >> t_ingest >> t_validate >> [t_missing, t_features]
    [t_missing, t_features] >> t_encode >> t_train >> t_evaluate >> t_branch
    t_branch >> [t_register, t_reject]
    [t_register, t_reject] >> t_compare >> end
