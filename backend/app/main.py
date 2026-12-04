"""
FastAPI Backend for:
Food Delivery Time Prediction and Customer Satisfaction Risk Intelligence

Clean, student-explainable REST API serving real dataset statistics,
trained ML predictions, 90% Conformal bounds, SHAP explanations, and What-If simulation.
"""

from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import BASE_DIR, CHARTS_DIR
from backend.app.services.ml_service import ml_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_service.initialize()
    yield


app = FastAPI(
    title="Food Delivery Time Prediction & Customer Satisfaction Risk Intelligence",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class OrderInput(BaseModel):
    distance_km: float = Field(5.4, ge=0.5, le=25.0)
    preparation_time_min: float = Field(22.0, ge=5.0, le=60.0)
    traffic: str = "Medium"
    weather: str = "Clear"
    hour: int = Field(19, ge=0, le=23)
    number_of_items: int = Field(3, ge=1, le=15)
    order_value: float = Field(550.0, ge=100.0, le=5000.0)
    restaurant_rating: float = Field(4.2, ge=3.0, le=5.0)
    courier_rating: float = Field(4.4, ge=3.0, le=5.0)
    estimated_delivery_min: Optional[float] = None


class WhatIfInput(BaseModel):
    distance_km: float = Field(5.4, ge=0.5, le=25.0)
    preparation_time_min: float = Field(22.0, ge=5.0, le=60.0)
    traffic: str = "High"
    weather: str = "Clear"
    order_value: float = Field(550.0, ge=100.0, le=5000.0)
    number_of_items: int = Field(3, ge=1, le=15)
    hour: int = Field(20, ge=0, le=23)
    restaurant_rating: float = Field(4.2, ge=3.0, le=5.0)
    courier_rating: float = Field(4.4, ge=3.0, le=5.0)
    order_volume_per_hr: float = Field(24.0, ge=5.0, le=100.0)
    kitchen_capacity_per_hr: float = Field(30.0, ge=5.0, le=100.0)
    courier_availability_pct: float = Field(100.0, ge=30.0, le=100.0)


@app.get("/api/health", tags=["System"])
def health():
    ml_service.initialize()
    return {
        "status": "healthy",
        "ml_initialized": ml_service.initialized,
        "raw_records": ml_service.cleaning_summary["raw_records"],
        "cleaned_records": ml_service.cleaning_summary["cleaned_records"],
    }


@app.get("/api/overview", tags=["Dashboard"])
def get_overview():
    ml_service.initialize()
    return ml_service.overview_cache


@app.get("/api/data-analysis", tags=["Dashboard"])
def get_data_analysis():
    ml_service.initialize()
    return ml_service.data_analysis_cache


@app.get("/api/satisfaction-analysis", tags=["Dashboard"])
def get_satisfaction_analysis():
    ml_service.initialize()
    return ml_service.satisfaction_cache


@app.post("/api/predict/delivery-time", tags=["Prediction"])
def predict_delivery_time(payload: OrderInput):
    return ml_service.predict_order(payload.model_dump())


@app.post("/api/predict/satisfaction", tags=["Prediction"])
def predict_satisfaction(payload: OrderInput):
    return ml_service.predict_order(payload.model_dump())


@app.post("/api/simulate", tags=["Simulation"])
def simulate(payload: WhatIfInput):
    return ml_service.run_what_if(payload.model_dump())


# Serve generated 300 DPI matplotlib/seaborn charts
if CHARTS_DIR.exists():
    app.mount("/charts", StaticFiles(directory=str(CHARTS_DIR)), name="eda-charts")

# Serve compiled React frontend
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
