

import math
import random
from typing import List, Dict, Any, Optional

SPORTS = ["Soccer", "Basketball", "Tennis", "Track & Field", "American Football"]
POSITIONS_BY_SPORT = {
    "Soccer": ["Forward", "Midfielder", "Defender", "Goalkeeper", "Winger"],
    "Basketball": ["Point Guard", "Shooting Guard", "Small Forward", "Power Forward", "Center"],
    "Tennis": ["Singles Baseline", "Serve & Volley", "All-Court"],
    "Track & Field": ["Sprinter (100m/200m)", "Middle Distance", "Long Distance", "Jumper", "Thrower"],
    "American Football": ["Quarterback", "Wide Receiver", "Running Back", "Linebacker", "Cornerback"]
}

FIRST_NAMES = ["Marcus", "Elena", "Carlos", "Sophia", "Javier", "Amara", "Lucas", "Maya", "Tariq", "Chloe",
               "David", "Zoe", "Kenji", "Aaliyah", "Liam", "Nina", "Gabriel", "Fatima", "Ethan", "Aria",
               "Siddharth", "Camila", "Antoine", "Freja", "Mateo", "Keiko", "Kofi", "Isabella", "Devon", "Yuki"]

LAST_NAMES = ["Silva", "Chen", "Mbappe", "Johnson", "Rodriguez", "Nakamura", "O'Connor", "Diallo", "Kim", "Patel",
              "Mueller", "Vargas", "Santos", "Novak", "Takahashi", "Al-Mansoor", "Dupont", "Larsson", "Gomez", "Dubois",
              "Williams", "Fernandez", "Okafor", "Zhang", "Rossi", "Kowalski", "Kovacs", "Sinclair", "Tanaka", "Mendoza"]


def generate_athlete_dataset(count: int = 60, seed: int = 42) -> List[Dict[str, Any]]:

    random.seed(seed)
    athletes = []
    
    for i in range(1, count + 1):
        sport = random.choice(SPORTS)
        position = random.choice(POSITIONS_BY_SPORT[sport])
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        age = random.randint(18, 34)
        
        # Base physical biometrics
        if sport == "Basketball":
            height_cm = round(random.uniform(185, 218), 1)
            weight_kg = round(random.uniform(80, 115), 1)
        elif sport == "American Football":
            height_cm = round(random.uniform(178, 198), 1)
            weight_kg = round(random.uniform(85, 130), 1)
        else:
            height_cm = round(random.uniform(165, 192), 1)
            weight_kg = round(random.uniform(58, 88), 1)
            
        vo2_max = round(random.uniform(48.0, 74.0), 1)
        sprint_speed_kmh = round(random.uniform(26.0, 36.5), 1)
        body_fat_pct = round(random.uniform(6.5, 16.0), 1)
        
        # Training load & Recovery metrics (Past 28 days)
        acute_load = round(random.uniform(1200, 3200), 1)  # 7-day AU
        chronic_load = round(random.uniform(1400, 2600), 1) # 28-day AU
        acwr = round(acute_load / max(chronic_load, 1.0), 2) # Acute:Chronic Workload Ratio
        
        hrv_ms = round(random.uniform(35.0, 115.0), 1)  # Heart Rate Variability
        sleep_hours = round(random.uniform(5.5, 9.5), 1)
        fatigue_index = round(random.uniform(1.5, 9.2), 1)  # 1 (Fresh) - 10 (Exhausted)
        muscle_asymmetry_pct = round(random.uniform(1.0, 14.5), 1) # Leg strength imbalance
        past_injuries_count = random.choices([0, 1, 2, 3], weights=[0.45, 0.35, 0.15, 0.05])[0]
        
        # Performance output metrics
        # Base performance score driven logically by biometrics, recovery & load balance
        recovery_factor = (hrv_ms / 100.0) * (sleep_hours / 8.0) * (1.0 - (fatigue_index / 12.0))
        acwr_penalty = abs(acwr - 1.15) * 15.0  # Optimal ACWR is ~1.0-1.3
        
        base_performance = 70.0 + (vo2_max * 0.25) + (sprint_speed_kmh * 0.4) + (recovery_factor * 15.0) - acwr_penalty - (muscle_asymmetry_pct * 0.6)
        performance_score = round(max(35.0, min(99.0, base_performance + random.uniform(-4, 4))), 1)
        
        # Injury risk calculation logic (Ground truth for synthetic dataset generation)
        injury_risk_score = (
            (acwr > 1.5) * 35.0 +
            (acwr < 0.8) * 15.0 +
            (fatigue_index > 7.0) * 25.0 +
            (hrv_ms < 45.0) * 20.0 +
            (muscle_asymmetry_pct > 8.0) * 20.0 +
            (past_injuries_count * 10.0) +
            (sleep_hours < 6.5) * 15.0
        )
        
        if injury_risk_score >= 50:
            injury_risk_level = "High"
        elif injury_risk_score >= 25:
            injury_risk_level = "Moderate"
        else:
            injury_risk_level = "Low"
            
        tactical_awareness = round(random.uniform(60, 98), 1)
        match_minutes_played = random.randint(120, 1800)
        
        athletes.append({
            "id": f"ATH-{i:03d}",
            "name": name,
            "sport": sport,
            "position": position,
            "age": age,
            "height_cm": height_cm,
            "weight_kg": weight_kg,
            "vo2_max": vo2_max,
            "sprint_speed_kmh": sprint_speed_kmh,
            "body_fat_pct": body_fat_pct,
            "acute_load": acute_load,
            "chronic_load": chronic_load,
            "acwr": acwr,
            "hrv_ms": hrv_ms,
            "sleep_hours": sleep_hours,
            "fatigue_index": fatigue_index,
            "muscle_asymmetry_pct": muscle_asymmetry_pct,
            "past_injuries_count": past_injuries_count,
            "performance_score": performance_score,
            "injury_risk_level": injury_risk_level,
            "injury_risk_score": round(injury_risk_score, 1),
            "tactical_awareness": tactical_awareness,
            "match_minutes_played": match_minutes_played
        })
        
    return athletes

# Global dataset instance
DATASET = generate_athlete_dataset()


def get_all_athletes() -> List[Dict[str, Any]]:
    """Return all athlete records."""
    return DATASET


def filter_athletes(sport: Optional[str] = None, 
                    injury_risk: Optional[str] = None, 
                    min_performance: Optional[float] = None) -> List[Dict[str, Any]]:
    """Filter dataset by criteria."""
    filtered = DATASET
    if sport and sport != "All":
        filtered = [a for a in filtered if a["sport"].lower() == sport.lower()]
    if injury_risk and injury_risk != "All":
        filtered = [a for a in filtered if a["injury_risk_level"].lower() == injury_risk.lower()]
    if min_performance is not None:
        filtered = [a for a in filtered if a["performance_score"] >= min_performance]
    return filtered


def get_dataset_summary() -> Dict[str, Any]:
    """Compute dataset statistical summary for EDA dashboards."""
    total = len(DATASET)
    high_risk = sum(1 for a in DATASET if a["injury_risk_level"] == "High")
    mod_risk = sum(1 for a in DATASET if a["injury_risk_level"] == "Moderate")
    low_risk = sum(1 for a in DATASET if a["injury_risk_level"] == "Low")
    
    avg_performance = round(sum(a["performance_score"] for a in DATASET) / max(total, 1), 1)
    avg_acwr = round(sum(a["acwr"] for a in DATASET) / max(total, 1), 2)
    avg_hrv = round(sum(a["hrv_ms"] for a in DATASET) / max(total, 1), 1)
    avg_sleep = round(sum(a["sleep_hours"] for a in DATASET) / max(total, 1), 1)
    
    # Sports breakdown
    by_sport = {}
    for s in SPORTS:
        sub = [a for a in DATASET if a["sport"] == s]
        if sub:
            by_sport[s] = {
                "count": len(sub),
                "avg_performance": round(sum(a["performance_score"] for a in sub) / len(sub), 1),
                "avg_acwr": round(sum(a["acwr"] for a in sub) / len(sub), 2)
            }
            
    return {
        "total_athletes": total,
        "risk_breakdown": {
            "High": high_risk,
            "Moderate": mod_risk,
            "Low": low_risk
        },
        "averages": {
            "performance_score": avg_performance,
            "acwr": avg_acwr,
            "hrv_ms": avg_hrv,
            "sleep_hours": avg_sleep
        },
        "by_sport": by_sport
    }
