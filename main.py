from fastapi import staticfiles
import joblib
import pandas as pd
from fastapi import FastAPI,HTTPException,Request,Form
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from fastapi.templating import Jinja2Templates

app=FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates=Jinja2Templates(directory="templates")

model=joblib.load('car_price_model.joblib')
feature_names=joblib.load('car_features.joblib')

class CarFeatures(BaseModel):
  year:int=Field(gt=1995,lt=2021,description="Year of the car")
  mileage:int=Field(gt=1000,description="Mileage of the car")
  tax:int=Field(gt=0,description="Tax of the car")
  mpg:float=Field(gt=0,description="Miles per gallon of the car")
  engineSize:float=Field(gt=0,lt=6,description="Engine size of the car")
  model:str=Field(description="Model of the car")
  transmission:str=Field(description="Transmission type of the car")
  fuelType:str=Field(description="Fuel type of the car")


@app.get("/")
def home(request: Request):
  return templates.TemplateResponse(
    request=request,
    name="index.html",
  )

@app.get("/health")
def health():
  return{
    "status":"running",
    "model":"Linear Regression",
    "features":feature_names,
    "avg_error":"$1986.45"
  }
@app.post("/predict")
def predict(car:CarFeatures):
  try:
    input_data=pd.DataFrame(0,  index=[0],columns=feature_names)

    input_data["year"]=car.year
    input_data["mileage"]=car.mileage 
    input_data["tax"]=car.tax
    input_data["mpg"]=car.mpg   
    input_data["engineSize"]=car.engineSize

    model_col=f'model_{car.model}'
    transmission_col=f'transmission_{car.transmission}'
    fueltype_col=f'fuelType_{car.fuelType}'

    for col in input_data.columns:
      if col.startswith("model_") and col == f"model_{car.model}":
        input_data[col] = 1
      elif col.startswith("transmission_") and col == f"transmission_{car.transmission}":
        input_data[col] = 1
      elif col.startswith("fuelType_") and col == f"fuelType_{car.fuelType}":
        input_data[col] = 1
    
    numericss=["year","mileage","tax","mpg","engineSize"]
    scaler= joblib.load('scaler.joblib')
    input_data[numericss] = scaler.transform(input_data[numericss])
    prediction=model.predict(input_data)
    return {
      "predicted_price": round(float(prediction[0]), 2) }
  except Exception as e:
    raise HTTPException(
      status_code=500,
      detail=f"An error occurred during prediction: {str(e)}"
    )


@app.post("/predict_form")
def predict_form(request:Request,
              year:int=Form(...),
              mileage:int=Form(...),
              tax:int=Form(...),
              mpg:float=Form(...),
              engineSize:float=Form(...),
              model_name:str=Form(...),
              transmission:str=Form(...),
              fuelType:str=Form(...)):
  try:
    input_data=pd.DataFrame(0,  index=[0],columns=feature_names)

    input_data["year"]=year
    input_data["mileage"]=mileage 
    input_data["tax"]=tax
    input_data["mpg"]=mpg   
    input_data["engineSize"]=engineSize

    model_col=f'model_{model_name}'
    transmission_col=f'transmission_{transmission}'
    fueltype_col=f'fuelType_{fuelType}'

    for col in input_data.columns:
      if col.startswith("model_") and col == f"model_{model_name}":
        input_data[col] = 1
      elif col.startswith("transmission_") and col == f"transmission_{transmission}":
        input_data[col] = 1
      elif col.startswith("fuelType_") and col == f"fuelType_{fuelType}":
        input_data[col] = 1
    
    numericss=["year","mileage","tax","mpg","engineSize"]
    scaler= joblib.load('scaler.joblib')
    input_data[numericss] = scaler.transform(input_data[numericss])
    prediction=model.predict(input_data)
    return templates.TemplateResponse(
      name="index.html",
      request=request,
      context={
        "prediction": round(float(prediction[0]), 2)
      }
    )
  
  except Exception as e:

        return templates.TemplateResponse(
    request=request,
    name="index.html",
    context={
        "prediction": f"Error: {str(e)}"
    }
)
    
   