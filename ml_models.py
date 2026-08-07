
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from dataset import get_all_athletes, DATASET

# Scikit-learn imports with graceful fallback handling
try:
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class PerformancePredictor:
    """Predicts Athlete Overall Performance Rating based on physical & workload metrics."""
    
    def __init__(self):
        self.is_trained = False
        self.model = None
        self.scaler = None
        self.feature_names = [
            "vo2_max", "sprint_speed_kmh", "acwr", "hrv_ms", 
            "sleep_hours", "fatigue_index", "muscle_asymmetry_pct", "past_injuries_count"
        ]
        self._train()

    def _train(self):
        athletes = get_all_athletes()
        df = pd.DataFrame(athletes)
        
        X = df[self.feature_names]
        y = df["performance_score"]
        
        if SKLEARN_AVAILABLE:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            
            self.model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=8)
            self.model.fit(X_scaled, y)
            self.is_trained = True
        else:
            # Fallback linear regression coefficients estimated from data domain
            self.coefs = np.array([0.25, 0.45, -12.0, 0.15, 2.1, -2.4, -0.65, -1.8])
            self.intercept = 48.0
            self.is_trained = True

    def predict(self, sample: Dict[str, float]) -> Dict[str, Any]:
        """Predict performance score and feature importance."""
        x_dict = {
            "vo2_max": [sample.get("vo2_max", 60.0)],
            "sprint_speed_kmh": [sample.get("sprint_speed_kmh", 30.0)],
            "acwr": [sample.get("acwr", 1.1)],
            "hrv_ms": [sample.get("hrv_ms", 75.0)],
            "sleep_hours": [sample.get("sleep_hours", 7.5)],
            "fatigue_index": [sample.get("fatigue_index", 4.0)],
            "muscle_asymmetry_pct": [sample.get("muscle_asymmetry_pct", 4.0)],
            "past_injuries_count": [sample.get("past_injuries_count", 0)]
        }
        x_df = pd.DataFrame(x_dict)[self.feature_names]
        
        if SKLEARN_AVAILABLE and self.model and self.scaler:
            x_scaled = self.scaler.transform(x_df)
            score = float(self.model.predict(x_scaled)[0])
            importances = dict(zip(self.feature_names, self.model.feature_importances_))
        else:
            # Math fallback
            x_vec = x_df.values
            score = float(np.dot(x_vec[0], self.coefs) + self.intercept)
            importances = {
                "vo2_max": 0.18, "sprint_speed_kmh": 0.22, "acwr": 0.15,
                "hrv_ms": 0.14, "sleep_hours": 0.12, "fatigue_index": 0.10,
                "muscle_asymmetry_pct": 0.05, "past_injuries_count": 0.04
            }
            
        score = round(max(30.0, min(99.0, score)), 1)
        
        # Sort feature importances
        sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        
        return {
            "predicted_performance_score": score,
            "feature_importance": [{"feature": k, "importance": round(float(v), 3)} for k, v in sorted_imp],
            "model_type": "RandomForestRegressor" if SKLEARN_AVAILABLE else "Analytical Linear Model"
        }


class InjuryRiskClassifier:
    """Classifies athlete injury risk level (Low, Moderate, High) & probabilities."""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = [
            "acwr", "hrv_ms", "sleep_hours", "fatigue_index",
            "muscle_asymmetry_pct", "past_injuries_count", "acute_load"
        ]
        self._train()

    def _train(self):
        athletes = get_all_athletes()
        df = pd.DataFrame(athletes)
        
        X = df[self.feature_names]
        y = df["injury_risk_level"]
        
        if SKLEARN_AVAILABLE:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=6)
            self.model.fit(X_scaled, y)

    def predict(self, sample: Dict[str, float]) -> Dict[str, Any]:
        """Predict injury risk class and probability distribution."""
        x_dict = {
            "acwr": [sample.get("acwr", 1.1)],
            "hrv_ms": [sample.get("hrv_ms", 75.0)],
            "sleep_hours": [sample.get("sleep_hours", 7.5)],
            "fatigue_index": [sample.get("fatigue_index", 4.0)],
            "muscle_asymmetry_pct": [sample.get("muscle_asymmetry_pct", 4.0)],
            "past_injuries_count": [sample.get("past_injuries_count", 0)],
            "acute_load": [sample.get("acute_load", 2000.0)]
        }
        x_df = pd.DataFrame(x_dict)[self.feature_names]
        
        acwr = sample.get("acwr", 1.1)
        hrv = sample.get("hrv_ms", 75.0)
        sleep = sample.get("sleep_hours", 7.5)
        fatigue = sample.get("fatigue_index", 4.0)
        asymmetry = sample.get("muscle_asymmetry_pct", 4.0)
        past_inj = sample.get("past_injuries_count", 0)
        
        if SKLEARN_AVAILABLE and self.model and self.scaler:
            x_scaled = self.scaler.transform(x_df)
            probs = self.model.predict_proba(x_scaled)[0]
            classes = self.model.classes_
            prob_dict = {c: round(float(p), 3) for c, p in zip(classes, probs)}
            risk_level = self.model.predict(x_scaled)[0]
        else:
            # Deterministic heuristic scoring
            risk_score = (
                (acwr > 1.5) * 35.0 + (acwr < 0.8) * 15.0 +
                (fatigue > 7.0) * 25.0 + (hrv < 45.0) * 20.0 +
                (asymmetry > 8.0) * 20.0 + (past_inj * 10.0) + (sleep < 6.5) * 15.0
            )
            if risk_score >= 50:
                risk_level = "High"
                prob_dict = {"High": 0.75, "Moderate": 0.20, "Low": 0.05}
            elif risk_score >= 25:
                risk_level = "Moderate"
                prob_dict = {"High": 0.15, "Moderate": 0.65, "Low": 0.20}
            else:
                risk_level = "Low"
                prob_dict = {"High": 0.05, "Moderate": 0.20, "Low": 0.75}

        # Key risk factors contributing to prediction
        risk_factors = []
        if acwr > 1.4:
            risk_factors.append(f"Acute Workload Spike (ACWR {acwr:.2f} > 1.4)")
        elif acwr < 0.8:
            risk_factors.append(f"Under-conditioning / Detraining (ACWR {acwr:.2f} < 0.8)")
        if fatigue > 6.5:
            risk_factors.append(f"Elevated Fatigue Index ({fatigue:.1f}/10)")
        if hrv < 50:
            risk_factors.append(f"Suppressed Autonomic Recovery (HRV {hrv:.1f}ms)")
        if asymmetry > 7.5:
            risk_factors.append(f"High Leg Strength Asymmetry ({asymmetry:.1f}%)")
        if sleep < 6.5:
            risk_factors.append(f"Sleep Deprivation ({sleep:.1f} hours/night)")

        if not risk_factors:
            risk_factors.append("Optimal Workload & High Recovery Baseline")

        return {
            "injury_risk_level": risk_level,
            "risk_probabilities": prob_dict,
            "risk_factors": risk_factors,
            "acwr_status": "Optimal Zone (1.0 - 1.3)" if 1.0 <= acwr <= 1.3 else ("Danger Spike (>1.4)" if acwr > 1.4 else "Low Load (<0.9)")
        }


class MatchTacticalSimulator:
    """Simulates tactical match outcome and team readiness using Monte Carlo sampling."""
    
    @staticmethod
    def simulate(lineup_athlete_ids: List[str], opponent_rating: float = 78.0, n_simulations: int = 500) -> Dict[str, Any]:
        all_athletes = {a["id"]: a for a in DATASET}
        lineup = [all_athletes[aid] for aid in lineup_athlete_ids if aid in all_athletes]
        
        if not lineup:
            # Fallback to top 11 athletes if unspecified
            lineup = DATASET[:11]
            
        avg_perf = float(np.mean([a["performance_score"] for a in lineup]))
        avg_acwr = float(np.mean([a["acwr"] for a in lineup]))
        avg_fatigue = float(np.mean([a["fatigue_index"] for a in lineup]))
        high_risk_count = sum(1 for a in lineup if a["injury_risk_level"] == "High")
        
        # Squad readiness index (0-100)
        squad_readiness = max(10.0, min(99.0, avg_perf - (avg_fatigue * 2.5) - (high_risk_count * 4.0)))
        
        # Monte Carlo simulation of match goals / points
        np.random.seed(42)
        home_lambda = max(0.5, (squad_readiness / opponent_rating) * 1.6)
        away_lambda = max(0.5, (opponent_rating / squad_readiness) * 1.4)
        
        home_scores = np.random.poisson(home_lambda, n_simulations)
        away_scores = np.random.poisson(away_lambda, n_simulations)
        
        wins = int(np.sum(home_scores > away_scores))
        draws = int(np.sum(home_scores == away_scores))
        losses = int(np.sum(home_scores < away_scores))
        
        win_prob = round((wins / n_simulations) * 100, 1)
        draw_prob = round((draws / n_simulations) * 100, 1)
        loss_prob = round((losses / n_simulations) * 100, 1)
        
        expected_goals_for = round(float(np.mean(home_scores)), 2)
        expected_goals_against = round(float(np.mean(away_scores)), 2)
        
        return {
            "squad_size": len(lineup),
            "squad_readiness_index": round(squad_readiness, 1),
            "opponent_rating": opponent_rating,
            "simulation_runs": n_simulations,
            "probabilities": {
                "win": win_prob,
                "draw": draw_prob,
                "loss": loss_prob
            },
            "expected_score": f"{expected_goals_for:.1f} - {expected_goals_against:.1f}",
            "tactical_insights": [
                f"Lineup average performance score: {avg_perf:.1f}/100",
                f"Squad fatigue index: {avg_fatigue:.1f}/10",
                f"High injury risk players starting: {high_risk_count}",
                "Pressing Efficiency: High" if squad_readiness > 80 else ("Pressing Efficiency: Moderate" if squad_readiness > 65 else "Pressing Efficiency: Low (Fatigue Risk)")
            ]
        }


# Model singletons
PERFORMANCE_PREDICTOR = PerformancePredictor()
INJURY_RISK_CLASSIFIER = InjuryRiskClassifier()
