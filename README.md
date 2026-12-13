<<<<<<< HEAD
# automl-deployment-engine
Automated Ml model selection ,deployment ,experiment tracking and monitoring platform on AWS.
=======
# AutoML Deployment Engine

A time-boxed MLOps prototype for CSV validation, preprocessing, automated model training, MLflow experiment tracking, FastAPI prediction, Streamlit dashboard, drift demonstration, and Docker deployment.

## Team responsibilities

1. Data engineering: `src/data/`
2. AutoML engine: `src/automl/`
3. MLflow: `src/mlops/`
4. FastAPI: `src/api/`
5. AWS and Docker deployment: `deployment/`
6. Streamlit and monitoring: `src/frontend/`, `src/monitoring/`

## Requirements

- Python 3.10 or 3.11
- Git
- Docker Engine/Desktop for container deployment
- An authorized AWS environment for cloud deployment

## Local setup (Windows PowerShell)

```powershell
git clone https://github.com/YOUR_USERNAME/automl-deployment-engine.git
cd automl-deployment-engine
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Create sample dataset

```bash
python datasets/create_dataset.py
```

## Run training from terminal

```bash
python run.py datasets/iris.csv --target target
```

## Run the dashboard and API locally

Terminal 1:

```bash
uvicorn src.api.api:app --host 0.0.0.0 --port 8000
```

Terminal 2:

```bash
streamlit run src/frontend/app.py
```

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs
- API health: http://localhost:8000/health

Train a model in the dashboard before using prediction. In the Prediction page, use the feature names displayed from the uploaded dataset.

## MLflow UI

```bash
mlflow ui --backend-store-uri ./mlruns --host 0.0.0.0 --port 5001
```

Open http://localhost:5001.

## Docker Compose

Run from the repository root:

```bash
docker compose -f deployment/docker-compose.yml build
docker compose -f deployment/docker-compose.yml up -d
```

Dashboard: http://localhost:8501

Stop:

```bash
docker compose -f deployment/docker-compose.yml down
```

The API is intentionally private to the Docker network in Compose. The dashboard reaches it at `http://api:8000`.

## AWS deployment

Use only an existing college-authorized EC2 instance or another deployment target approved by the college. Verify billing restrictions, IAM permissions, network access, and resource availability first. Do not create paid resources without approval.

On an authorized EC2 host with Docker and Git installed:

```bash
git clone https://github.com/YOUR_USERNAME/automl-deployment-engine.git
cd automl-deployment-engine
docker compose -f deployment/docker-compose.yml build
docker compose -f deployment/docker-compose.yml up -d
docker ps
```

Ask the college administrator to configure approved inbound access to TCP 8501 from the intended demonstration audience. Keep the API port private. Do not expose SSH to the whole internet. Use the college's approved access method.

## Important limitations

- Task inference is heuristic; users must confirm whether the selected target is classification or regression.
- Drift detection compares numerical feature means and is a demonstration, not continuous production monitoring.
- Retraining/promotion is a prototype. Production promotion should compare champion and candidate models on the same fixed validation set, use separate candidate/active artifacts, and include approval, audit, and rollback controls.
- MLflow uses local file tracking; it is not a shared production tracking server.
- AWS cost and Free Tier eligibility are account-specific. Check with the college administrator.

## Security

Never commit AWS credentials, SSH private keys, `.env` secrets, or private datasets. Use college-approved IAM roles/SSO and secret-management practices.
>>>>>>> 14c3906 (Initial poject upload)
