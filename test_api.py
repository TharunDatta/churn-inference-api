import pytest
from fastapi.testclient import TestClient
from app import app

EXAMPLE={'tenure_months':4,'support_tickets':4,'monthly_spend_inr':499.0,'last_login_days':22,'payment_failures':1,'weekly_usage_hours':3.5,
         'satisfaction_score':2.2,'plan_type':'Basic','contract_type':'Monthly','signup_channel':'Web','auto_pay':'No'}
@pytest.fixture
def client():
    with TestClient(app) as c: yield c
def test_health(client):
    r=client.get('/health'); assert r.status_code==200; assert r.json()['status']=='ok'
def test_prediction_schema_probability_and_threshold(client):
    r=client.post('/predict',json=EXAMPLE); assert r.status_code==200,r.text
    result=r.json()
    assert set(result)=={'churn_probability','non_churn_probability','prediction','threshold','review_required','model_name','intended_use'}
    assert 0<=result['churn_probability']<=1 and 0<=result['non_churn_probability']<=1
    assert result['churn_probability']+result['non_churn_probability']==pytest.approx(1)
    assert (result['prediction']=='churn')==(result['churn_probability']>=result['threshold'])
def test_deterministic(client):
    assert client.post('/predict',json=EXAMPLE).json()==client.post('/predict',json=EXAMPLE).json()
@pytest.mark.parametrize('field,value',[('tenure_months',-1),('support_tickets',101),('last_login_days','bad'),('monthly_spend_inr',-1),('satisfaction_score',5.1),('contract_type','weekly'),('auto_pay','maybe'),('plan_type','Unknown')])
def test_invalid_field(client,field,value):
    assert client.post('/predict',json={**EXAMPLE,field:value}).status_code==422
def test_missing_required_field(client):
    body=EXAMPLE.copy();body.pop('tenure_months');assert client.post('/predict',json=body).status_code==422
def test_extra_fields_are_blocked(client):
    assert client.post('/predict',json={**EXAMPLE,'customer_id':'real person'}).status_code==422
def test_null_values_review(client):
    r=client.post('/predict',json={**EXAMPLE,'monthly_spend_inr':None,'plan_type':None})
    assert r.status_code==200,r.text
    assert r.json()['review_required'] is True
def test_outside_simulation_range_review(client):
    r=client.post('/predict',json={**EXAMPLE,'last_login_days':90})
    assert r.status_code==200 and r.json()['review_required'] is True
def test_malformed_json(client):
    assert client.post('/predict',content='{',headers={'Content-Type':'application/json'}).status_code==422
def test_missing_model_503(client,monkeypatch):
    monkeypatch.setattr(app.state,'model',None)
    assert client.get('/health').status_code==503
    assert client.post('/predict',json=EXAMPLE).status_code==503
def test_docs_and_not_found(client):
    assert client.get('/openapi.json').status_code==200
    assert client.get('/does-not-exist').status_code==404
