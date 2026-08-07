
import json
from typing import Dict, Any, List, Optional
from dataset import filter_athletes, get_dataset_summary, DATASET
from ml_models import PERFORMANCE_PREDICTOR, INJURY_RISK_CLASSIFIER, MatchTacticalSimulator


class SportsAnalyticsAgent:
   

    def __init__(self):
        self.tools = {
            "query_squad_data": self._tool_query_squad_data,
            "run_performance_model": self._tool_run_performance_model,
            "assess_injury_risk": self._tool_assess_injury_risk,
            "generate_coaching_plan": self._tool_generate_coaching_plan,
            "simulate_match_tactics": self._tool_simulate_match_tactics
        }

    def run_agent(self, user_query: str) -> Dict[str, Any]:
        """Runs the AI Agent on a given sports performance query, returning reasoning steps & final report."""
        query_lower = user_query.lower()
        trace = []
        
        # Step 1: Initial Reasoning & Strategy Formulation
        trace.append({
            "step": 1,
            "phase": "Thought",
            "title": "Intent Classification & Task Decomposition",
            "content": f"User Query: '{user_query}'. Analyzing intent to determine required ML models and dataset queries."
        })
        
        # Determine tool sequence based on query analysis
        actions = []
        if "injury" in query_lower or "risk" in query_lower or "acwr" in query_lower or "fatigue" in query_lower:
            actions.append(("query_squad_data", {"injury_risk": "High"}))
            actions.append(("assess_injury_risk", {"acwr": 1.55, "hrv_ms": 42.0, "fatigue_index": 7.8, "sleep_hours": 5.8}))
            actions.append(("generate_coaching_plan", {"focus": "Injury Mitigation & Load Reduction"}))
        elif "simulate" in query_lower or "tactics" in query_lower or "match" in query_lower or "game" in query_lower:
            actions.append(("query_squad_data", {"sport": "Soccer"}))
            actions.append(("simulate_match_tactics", {"opponent_rating": 82.0}))
            actions.append(("generate_coaching_plan", {"focus": "Match Readiness Optimization"}))
        elif "predict" in query_lower or "score" in query_lower or "sprint" in query_lower or "performance" in query_lower:
            actions.append(("run_performance_model", {"vo2_max": 65.0, "sprint_speed_kmh": 32.5, "acwr": 1.15, "hrv_ms": 82.0, "sleep_hours": 8.0, "fatigue_index": 3.0}))
            actions.append(("query_squad_data", {"min_performance": 80.0}))
            actions.append(("generate_coaching_plan", {"focus": "Peak Performance Maintenance"}))
        else:
            # General Squad & Performance Analysis
            actions.append(("query_squad_data", {"sport": "All"}))
            actions.append(("assess_injury_risk", {"acwr": 1.25, "hrv_ms": 68.0, "fatigue_index": 4.5}))
            actions.append(("generate_coaching_plan", {"focus": "Holistic Athletic Development"}))

        # Execute Tools and log trace
        tool_results = []
        for i, (tool_name, tool_kwargs) in enumerate(actions, start=2):
            tool_func = self.tools.get(tool_name)
            if tool_func:
                trace.append({
                    "step": i,
                    "phase": "Tool Call",
                    "title": f"Invoking Tool: `{tool_name}`",
                    "tool": tool_name,
                    "arguments": tool_kwargs
                })
                
                result = tool_func(**tool_kwargs)
                tool_results.append((tool_name, result))
                
                trace.append({
                    "step": i + 0.5,
                    "phase": "Observation",
                    "title": f"Output from `{tool_name}`",
                    "result_summary": str(result)[:300] + "..." if len(str(result)) > 300 else str(result),
                    "full_result": result
                })

        # Final Synthesis Step
        final_report = self._synthesize_final_report(user_query, tool_results)
        
        trace.append({
            "step": len(trace) + 1,
            "phase": "Final Synthesis",
            "title": "Generating Comprehensive Executive Recommendations",
            "content": "Synthesized insights from ML models, workload calculations, and squad telemetry."
        })

        return {
            "query": user_query,
            "reasoning_trace": trace,
            "final_report": final_report
        }

    # Tool implementations
    def _tool_query_squad_data(self, sport: str = "All", injury_risk: str = "All", min_performance: float = 0.0) -> Dict[str, Any]:
        filtered = filter_athletes(sport=sport, injury_risk=injury_risk, min_performance=min_performance)
        return {
            "matched_count": len(filtered),
            "sample_athletes": [
                {
                    "name": a["name"], "sport": a["sport"], "position": a["position"],
                    "perf_score": a["performance_score"], "injury_risk": a["injury_risk_level"],
                    "acwr": a["acwr"], "hrv": a["hrv_ms"], "fatigue": a["fatigue_index"]
                }
                for a in filtered[:5]
            ],
            "average_performance": round(sum(a["performance_score"] for a in filtered) / max(len(filtered), 1), 1) if filtered else 0.0
        }

    def _tool_run_performance_model(self, **kwargs) -> Dict[str, Any]:
        return PERFORMANCE_PREDICTOR.predict(kwargs)

    def _tool_assess_injury_risk(self, **kwargs) -> Dict[str, Any]:
        return INJURY_RISK_CLASSIFIER.predict(kwargs)

    def _tool_generate_coaching_plan(self, focus: str = "General") -> Dict[str, Any]:
        return {
            "coaching_focus": focus,
            "workload_periodization": "Microcycle 7-day reduction of acute load by 15-20%. Target ACWR: 1.10 - 1.25.",
            "recovery_protocol": "Cold water immersion (12°C for 10 min), target 8.5h sleep/night, HRV biofeedback breathing.",
            "nutrition_supplementation": "High protein recovery intake (1.8g/kg), Tart cherry juice (anti-inflammatory), Electrolyte hydration.",
            "rehabilitation_focus": "Nordic hamstring curls, single-leg eccentric squats to correct strength asymmetry below 5%."
        }

    def _tool_simulate_match_tactics(self, opponent_rating: float = 80.0) -> Dict[str, Any]:
        return MatchTacticalSimulator.simulate(lineup_athlete_ids=[a["id"] for a in DATASET[:11]], opponent_rating=opponent_rating)

    def _synthesize_final_report(self, query: str, tool_results: List[Any]) -> Dict[str, Any]:
        """Formats actionable executive summary from tool outputs."""
        report_sections = []
        
        for tool_name, res in tool_results:
            if tool_name == "query_squad_data":
                report_sections.append(f"**Squad Data Overview**: Found {res['matched_count']} matching athletes. Average squad performance: {res['average_performance']}/100.")
            elif tool_name == "assess_injury_risk":
                report_sections.append(f"**ML Injury Assessment**: Risk Level: **{res['injury_risk_level']}** (Confidence: {res['risk_probabilities'].get(res['injury_risk_level'], 0)*100:.0f}%). Key Factors: {', '.join(res['risk_factors'])}.")
            elif tool_name == "run_performance_model":
                top_feat = res['feature_importance'][0]['feature'] if res['feature_importance'] else 'vo2_max'
                report_sections.append(f"**ML Performance Rating**: Predicted Score: **{res['predicted_performance_score']}/100**. Primary driving feature: `{top_feat}`.")
            elif tool_name == "simulate_match_tactics":
                report_sections.append(f"**Tactical Match Simulation**: Win Probability: **{res['probabilities']['win']}%** | Expected Score: **{res['expected_score']}** | Squad Readiness Index: **{res['squad_readiness_index']}/100**.")
            elif tool_name == "generate_coaching_plan":
                report_sections.append(f"**Targeted Coaching & Recovery Plan**:\n- *Load*: {res['workload_periodization']}\n- *Recovery*: {res['recovery_protocol']}\n- *Rehab*: {res['rehabilitation_focus']}")

        return {
            "title": f"Sports Performance Analysis Report",
            "summary": "\n\n".join(report_sections),
            "key_takeaways": [
                "ACWR workload monitoring is recommended daily to maintain ratios within the 1.0 - 1.3 optimal safety zone.",
                "Athletes exhibiting HRV below 50ms should undergo light recovery sessions instead of high-intensity drills.",
                "Targeted strength asymmetry exercises reduce non-contact lower-limb injury probabilities by up to 45%."
            ]
        }


# Agent singleton
AI_AGENT = SportsAnalyticsAgent()
