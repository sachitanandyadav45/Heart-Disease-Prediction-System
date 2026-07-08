#api

from fastapi import FastAPI

import pandas as pd

from app.model import load_data
from app.schema import Cardio

app=FastAPI()
model,scaler=load_data()

@app.get('/')
def home():
    return 'welcome to cardiovascular disease prediction application'

@app.post('/predict-cardio')
def predict(data:Cardio):
    input_data=pd.DataFrame([
        data.model_dump()
    ])

    input_scaler=scaler.transform(input_data)
    prediction=model.predict(input_scaler)[0]
    return{
        "prediction_status":int(prediction),
        "status":"likely to be healthy" if prediction==0 else "Likely to be unhealthy"
    }
