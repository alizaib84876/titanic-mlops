FROM apache/airflow:2.9.1-python3.10
RUN pip install --no-cache-dir \
    "mlflow==2.13.0" \
    "scikit-learn==1.4.2" \
    "pandas==2.1.4" \
    "numpy==1.26.4"
