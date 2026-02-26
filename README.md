# ⚡ WattWise — AI-Powered Household Electricity Analyzer

**Edunet Foundation | Skill4Future Capstone | Green AI Track | Feb 2026**

## What It Does
WattWise takes your BESCOM electricity bill + home profile and uses 3 ML models to:
- Break down your bill appliance by appliance (AC, Geyser, WM, Fridge, Lighting, Other)
- Assign your household to one of 4 Bangalore energy personas
- Detect if you're a high-wastage household (Isolation Forest)
- Recommend specific actions with exact ₹ savings per month
- Let you set a TARGET BILL and build a personalized action plan to hit it

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Data
- 14 real Bangalore household survey responses (Feb 2026)
- Augmented with 200 BEE-calibrated synthetic households
- BEE wattage database (27 appliances)
- KERC April 2025 tariff (₹5.80/unit + ₹0.36 surcharge)
- Gruha Jyothi FY2025-26 (200 free units)
- CEA India v21.0 emission factor (0.710 kg CO₂/kWh)

## ML Pipeline
1. **K-Means Clustering** — 4 household personas
2. **Random Forest Regressor** — per-appliance kWh prediction (MultiOutputRegressor)
3. **Isolation Forest** — anomaly detection (contamination=0.08)

## Green AI Stats
- Training CO₂: < 0.001g (CodeCarbon equivalent)
- GPU required: 0 (CPU only)
- Training time: ~60 seconds

## Pages
- 🏠 Home — Overview and methodology
- ⚡ Analyze My Bill — The main prediction engine
- 📊 Bangalore Insights — EDA from real survey data
- 🌿 Green AI Report — Carbon comparison and impact

## streamlit link
https://wattwiser-mwy6dxwdvtob3zebkpmmwu.streamlit.app/
