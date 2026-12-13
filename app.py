from pathlib import Path

import pickle
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parent
model_file = PROJECT_ROOT / 'models' / 'final_model.bin'


app = FastAPI(title = 'Customer churn prediction API')

with open(model_file, 'rb') as f_in:
    churn_model = pickle.load(f_in)


class Customer(BaseModel):
    customerid: str
    gender: str
    seniorcitizen: int
    partner: str
    dependents: str
    tenure: int
    phoneservice: str
    multiplelines: str
    internetservice: str
    onlinesecurity: str
    onlinebackup: str
    deviceprotection: str
    techsupport: str
    streamingtv: str
    streamingmovies: str
    contract: str
    paperlessbilling: str
    paymentmethod: str
    monthlycharges: float
    totalcharges: float

@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running"}

@app.post('/predict')
def predict_churn(customer: Customer):
    customer_data = pd.DataFrame([customer.model_dump()])

    customer_data = customer_data.drop(columns='customerid')
    churn_probability = churn_model.predict_proba(customer_data)[0,1]

    churn = churn_probability >= 0.5

    result = {
        'customerid': customer.customerid,
        'churn_probability': float(churn_probability),
        'churn': bool(churn)
    }

    return result




