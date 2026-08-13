from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# ============================================
# CREATE FASTAPI APP
# ============================================

app = FastAPI(
    title="Machine Output Prediction API",
    description="Predict hourly machine output using Linear Regression",
    version="1.0"
)

# ============================================
# PATHS
# ============================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "machine_output_model.pkl"
)

COLUMNS_PATH = os.path.join(
    BASE_DIR,
    "model",
    "model_columns.pkl"
)

HTML_PATH = os.path.join(
    BASE_DIR,
    "app",
    "index.html"
)

CSS_PATH = os.path.join(
    BASE_DIR,
    "app",
    "style.css"
)

# ============================================
# LOAD MODEL
# ============================================

model = joblib.load(MODEL_PATH)
model_columns = joblib.load(COLUMNS_PATH)


# ============================================
# INPUT DATA
# ============================================

class MachineInput(BaseModel):

    Injection_Temperature: float
    Injection_Pressure: float
    Cycle_Time: float
    Cooling_Time: float
    Material_Viscosity: float
    Ambient_Temperature: float
    Machine_Age: float
    Operator_Experience: float
    Maintenance_Hours: float

    Shift: str
    Machine_Type: str
    Material_Grade: str
    Day_of_Week: str

    Hour: int
    Day: int
    Month: int
    DayOfWeek: int

    Efficiency_Score: float
    Machine_Utilization: float


# ============================================
# FRONTEND
# ============================================

@app.get("/")
def home():

    return FileResponse(HTML_PATH)


@app.get("/style.css")
def get_css():

    return FileResponse(CSS_PATH)


# ============================================
# API STATUS
# ============================================

@app.get("/api")
def api_status():

    return {
        "message": "Machine Output Prediction API is running"
    }


# ============================================
# PREDICTION
# ============================================

@app.post("/predict")
def predict(data: MachineInput):

    # Convert input to dictionary
    input_data = data.model_dump()

    # ----------------------------------------
    # Calculate derived features
    # ----------------------------------------

    input_data["Temperature_Pressure_Ratio"] = (
        input_data["Injection_Temperature"]
        / input_data["Injection_Pressure"]
    )

    input_data["Total_Cycle_Time"] = (
        input_data["Cycle_Time"]
        + input_data["Cooling_Time"]
    )

    # ----------------------------------------
    # Create DataFrame
    # ----------------------------------------

    input_df = pd.DataFrame([input_data])

    # ----------------------------------------
    # Prediction (handled by pipeline)
    # ----------------------------------------

    prediction = model.predict(input_df)[0]

    # ----------------------------------------
    # Return result
    # ----------------------------------------

    return {
        "predicted_parts_per_hour": round(float(prediction), 2)
    }