"""Validated inference API for the educational synthetic churn model."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import json
import logging
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

ROOT=Path(__file__).resolve().parent
logger=logging.getLogger(__name__)
class Payload(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    tenure_months:int=Field(ge=0,le=120)
    support_tickets:int=Field(ge=0,le=100)
    monthly_spend_inr:float|None=Field(default=None,ge=0,le=100000)
    last_login_days:int=Field(ge=0,le=365)
    payment_failures:int=Field(ge=0,le=100)
    weekly_usage_hours:float|None=Field(default=None,ge=0,le=168)
    satisfaction_score:float|None=Field(default=None,ge=1,le=5)
    plan_type:Literal['Basic','Standard','Pro']|None=None
    contract_type:Literal['Monthly','Annual','Two-year']
    signup_channel:Literal['Web','Mobile','Partner']|None=None
    auto_pay:Literal['Yes','No']
class Prediction(BaseModel):
    churn_probability:float=Field(ge=0,le=1)
    non_churn_probability:float=Field(ge=0,le=1)
    prediction:Literal['churn','retain']
    threshold:float=Field(ge=0,le=1)
    review_required:bool
    model_name:str
    intended_use:str='Educational synthetic data simulation; do not automate customer decisions.'
@asynccontextmanager
async def lifespan(app:FastAPI):
    app.state.model=None
    app.state.metadata=None
    try:
        app.state.metadata=json.loads((ROOT/'model_metadata.json').read_text())
        app.state.model=joblib.load(ROOT/'champion.joblib')
    except Exception:
        logger.exception('Model artifact failed to load')
    yield
    app.state.model=None
app=FastAPI(title='Churn Inference API',version='1.0.0',description='Educational demonstration of a synthetic subscription churn model. No personal identifiers accepted.',lifespan=lifespan)
@app.get('/health')
def health():
    if app.state.model is None: raise HTTPException(status_code=503,detail='Model unavailable')
    return {'status':'ok','model':app.state.metadata['champion']}
@app.get('/')
def root():
    return {'service':'Churn Inference API','docs':'/docs','health':'/health','predict':'POST /predict'}
@app.post('/predict',response_model=Prediction)
def predict(payload:Payload):
    if app.state.model is None: raise HTTPException(status_code=503,detail='Model unavailable')
    data=payload.model_dump()
    meta=app.state.metadata
    try:
        frame=pd.DataFrame([data],columns=meta['feature_order'])
        prob=float(app.state.model.predict_proba(frame)[0][1])
        threshold=float(meta['threshold'])
        missing=any(v is None for v in data.values())
        outside=(payload.tenure_months>72 or payload.support_tickets>12 or payload.last_login_days>60 or payload.payment_failures>8)
        return Prediction(churn_probability=prob,non_churn_probability=1-prob,prediction='churn' if prob>=threshold else 'retain',
                          threshold=threshold,review_required=missing or outside or abs(prob-threshold)<.10,model_name=meta['champion'])
    except Exception:
        logger.exception('Prediction failed')
        raise HTTPException(status_code=500,detail='Prediction failed') from None
