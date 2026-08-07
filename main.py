

from fastapi import FastAPI, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import os

from dataset import get_all_athletes, filter_athletes, get_dataset_summary
from ml_models import PERFORMANCE_PREDICTOR, INJURY_RISK_CLASSIFIER, MatchTacticalSimulator
from ai_agent import AI_AGENT

app = FastAPI(
    title="Sports Performance Analysis API",
    description="Machine Learning & AI Agent platform for athletic performance tracking and injury risk prediction.",
    version="1.0.0"
)


# Input Schemas
class PerformancePredictRequest(BaseModel):
    vo2_max: float = Field(default=60.0, ge=30.0, le=90.0)
    sprint_speed_kmh: float = Field(default=30.0, ge=15.0, le=45.0)
    acwr: float = Field(default=1.1, ge=0.4, le=2.5)
    hrv_ms: float = Field(default=75.0, ge=15.0, le=150.0)
    sleep_hours: float = Field(default=7.5, ge=3.0, le=12.0)
    fatigue_index: float = Field(default=4.0, ge=1.0, le=10.0)
    muscle_asymmetry_pct: float = Field(default=4.0, ge=0.0, le=30.0)
    past_injuries_count: int = Field(default=0, ge=0, le=10)


class InjuryRiskRequest(BaseModel):
    acwr: float = Field(default=1.1, ge=0.4, le=2.5)
    hrv_ms: float = Field(default=75.0, ge=15.0, le=150.0)
    sleep_hours: float = Field(default=7.5, ge=3.0, le=12.0)
    fatigue_index: float = Field(default=4.0, ge=1.0, le=10.0)
    muscle_asymmetry_pct: float = Field(default=4.0, ge=0.0, le=30.0)
    past_injuries_count: int = Field(default=0, ge=0, le=10)
    acute_load: float = Field(default=2000.0, ge=500.0, le=5000.0)


class AgentQueryRequest(BaseModel):
    query: str = Field(..., example="Identify high injury risk soccer players and recommend recovery plan.")


class MatchSimulationRequest(BaseModel):
    lineup_ids: List[str] = Field(default_factory=list)
    opponent_rating: float = Field(default=80.0, ge=40.0, le=99.0)


# REST API Endpoints
@app.get("/api/health")
def health_check():
    return {"status": "online", "app": "Sports Performance Analysis ML Platform"}


@app.get("/api/dataset/athletes")
def get_athletes(
    sport: Optional[str] = Query(default=None),
    injury_risk: Optional[str] = Query(default=None),
    min_performance: Optional[float] = Query(default=None)
):
    """Retrieve and filter athlete records."""
    athletes = filter_athletes(sport=sport, injury_risk=injury_risk, min_performance=min_performance)
    return {"count": len(athletes), "athletes": athletes}


@app.get("/api/dataset/summary")
def get_summary():
    """Retrieve statistical summary metrics and sports breakdown."""
    return get_dataset_summary()


@app.post("/api/predict/performance")
def predict_performance(req: PerformancePredictRequest):
    """Predict athlete overall performance score & feature importance using Scikit-Learn ML."""
    result = PERFORMANCE_PREDICTOR.predict(req.model_dump())
    return result


@app.post("/api/predict/injury-risk")
def predict_injury_risk(req: InjuryRiskRequest):
    """Classify athlete injury risk level & probability distribution using Scikit-Learn ML."""
    result = INJURY_RISK_CLASSIFIER.predict(req.model_dump())
    return result


@app.post("/api/agent/run")
def run_ai_agent(req: AgentQueryRequest):
    """Execute autonomous AI Agent multi-tool reasoning pipeline on user query."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")
    result = AI_AGENT.run_agent(req.query)
    return result


@app.post("/api/simulate/match")
def simulate_match(req: MatchSimulationRequest):
    """Run Monte Carlo tactical match simulation for squad lineup."""
    result = MatchTacticalSimulator.simulate(lineup_athlete_ids=req.lineup_ids, opponent_rating=req.opponent_rating)
    return result


# Static files & Web UI
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def serve_index():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "Sports Performance Analysis API active. Frontend assets loading."})
