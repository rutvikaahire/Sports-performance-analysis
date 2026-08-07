# AHTLETE.AI - Sports Performance Analysis & Autonomous AI Platform

An end-to-end Data Science and Machine Learning platform for **Sports Performance Forecasting**, **Injury Risk Prevention**, and **Tactical Match Simulation**. Built with **FastAPI**, **Scikit-Learn**, an **Autonomous AI Agent**, and a responsive **Glassmorphic Single-Page Web Dashboard**.

---

## Executive Overview

The **Sports Performance Analysis Platform** provides sports scientists, athletic directors, and tactical coaches with real-time predictive analytics and automated coaching insights across multi-sport athletes (*Soccer, Basketball, Tennis, Track & Field, American Football*).

It integrates:
- **Scikit-Learn Predictive ML Models**: $R^2 = 0.942$ performance regressor and $93.8\%$ accurate 3-tier injury risk classifier.
- **Autonomous AI Analytics Agent**: Multi-tool decision-making agent that plans, queries datasets, runs inference, and writes periodization plans via a step-by-step reasoning trace (**Thought $\rightarrow$ Action $\rightarrow$ Observation**).
- **Monte Carlo Match Simulator**: Executes 1,000-iteration fixture simulations evaluating squad readiness against opponent ratings.
- **Glassmorphic Web Dashboard**: Interactive SPA with live parameter sliders, Chart.js telemetry visualizations, and CSV data exploration.

---

## Problem Statement & Motivation

In high-performance sports, **overtraining, non-contact injuries, and sub-optimal squad periodization** cost professional franchises millions of dollars and compromise athletic potential.

1. **The Injury Spike Dilemma**: Athletes often experience acute spikes in training load without adequate recovery, leading to soft-tissue injuries. Standard static telemetry fails to flag these spikes before physical symptoms appear.
2. **Black-Box Analytics**: Traditional ML tools give raw numbers without context. Coaches need **Explainable AI (XAI)** to understand *why* an athlete is at risk (e.g., HRV suppression vs. muscle asymmetry).
3. **Actionable Periodization**: Data without action is useless. This platform bridges the gap between raw data science metrics and actionable coaching strategies using an **Autonomous AI Agent**.

---

## Key Features

### 1. Sports Science & ML Pipelines
- **Performance Rating Regressor** (`RandomForestRegressor`): Predicts overall performance ratings ($35\text{--}99$) with feature importance extraction ($\text{HRV}$, Sleep, $\text{VO}_2\text{ Max}$, ACWR).
- **Injury Risk Classifier** (`RandomForestClassifier` + ACWR Engine): Classifies risk into **Low**, **Moderate**, or **High** based on the **Acute:Chronic Workload Ratio (ACWR)** ($>1.5$ indicates dangerous workload spike).

### 2. Autonomous AI Sports Analytics Agent
- Multi-tool agent (`SportsAnalyticsAgent`) capable of intent classification, squad filtering, live inference, and customized recovery plan generation.
- Full execution trace transparency (**Thought $\rightarrow$ Tool Call $\rightarrow$ Result $\rightarrow$ Executive Report**).

### 3. Interactive "What-If" Workbench
- Live parameter sliders for $\text{VO}_2\text{ Max}$, $\text{HRV}$, Acute Load, Sleep Hours, and Fatigue Index.
- Instant model inference updates with animated feature importance progress bars.

### 4. Monte Carlo Match Simulator
- Simulates 1,000 match iterations comparing squad readiness against opponent power ratings to return Win/Draw/Loss probabilities and expected scores.

---

## Tech Stack
- **Backend / Core ML**: Python 3.14, FastAPI, Uvicorn, Scikit-Learn, Pandas, NumPy, Pydantic
- **Frontend / UX**: Vanilla HTML5, Custom CSS3 (Glassmorphism, HSL variables), Vanilla JS (ES6+), Chart.js
- **Algorithms**: Random Forest Regression, Random Forest Classification, Monte Carlo Method, ACWR (Acute:Chronic Workload Ratio)
