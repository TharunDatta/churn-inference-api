# Churn Inference API
A FastAPI microservice packaging the validation-selected champion from the companion Churn Model Selection project. Model trained only on a reproducible **synthetic** dataset. Not suitable for actual retention decisions.

## Architecture
```
JSON request -> Pydantic validation -> ordered feature dataframe
             -> persisted preprocessing (impute, scale, encode)
             -> champion estimator -> probability, decision threshold, review flag
```
Training uses split-first data and 5-fold stratified tuning, validation-only champion and cost threshold selection, untouched test evaluation. Model metadata records exact feature order, metrics and threshold. Service loads the trusted local artifact once at startup and returns 503 if unavailable. Validate/write no customer IDs. Missing optional features use training imputation; uncertainty, missing fields and out-of-range simulation observations raise review flags. No automatic outreach.

## Local setup
```bash
pip install -r requirements-dev.txt
python -m pytest -q
uvicorn app:app --host 127.0.0.1 --port 8000
```
Interactive API docs: http://localhost:8000/docs.

## Docker
```bash
docker build -t churn-inference-api .
docker run --rm -p 8000:8000 churn-inference-api
```
Dockerfile uses pinned Python requirements, non-root runtime, health check. Container execution requires Docker.

## Endpoints
- GET /health: 200 ready; 503 missing model
- GET /: navigation
- POST /predict: 200 validated prediction; 422 malformed or invalid input; 503 model unavailable; 500 unexpected inference failure (generic message).
- GET /docs: Swagger; GET /openapi.json: schema.
```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"tenure_months":4,"support_tickets":4,"monthly_spend_inr":499.0,"last_login_days":22,"payment_failures":1,"weekly_usage_hours":3.5,"satisfaction_score":2.2,"plan_type":"Basic","contract_type":"Monthly","signup_channel":"Web","auto_pay":"No"}'
```
Response includes complementary probabilities, threshold-based class, threshold, review flag, champion name and a usage limitation. See model metadata for evaluation. The API uses only a trusted local Joblib file. In a real service use authentication, rate limits, aggregate monitoring and a validated versioned model before rollout.


Validation: 18 local tests passed. Dockerfile supplied; container build unavailable in the development environment.


## Repository files
Code, notebook(s), trained artifacts and observed evaluation outputs are directly browseable here. Rerunning the training or analysis scripts regenerates the nested data, results and artifacts directories where applicable.
