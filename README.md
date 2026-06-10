## Innovo Group's Delay Risk Dashboard 

An operational analytics dashboard that predicts delay risk for construction projects, explains the drivers behind each prediction, and simulates how risk would change under different management interventions.

Built during my internship at Innovo Group, Dubai as a prototype for the project management team.

---

## What It Does

The dashboard takes live project signals (schedule progress, labor levels, material delays, inspection outcomes, and budget pressure) and produces:

- **A delay-risk score** (0–100%) classifying the project as Low, Medium, or High risk
- **A business impact estimate** showing predicted delay days and total cost exposure in dollars
- **Driver explanations** identifying which factors are pushing this specific project's risk up or down
- **Scenario simulations** showing how risk would drop if management addresses the top issues

Each prediction is project-specific, the dashboard reads the actual operational signals and calculates the insights, rather than applying generic rules or hardcoded weights.

---

## How It Works

The system combines three machine learning models with explainable AI:

| Component | Purpose |
|---|---|
| Random Forest **Classifier** | Predicts the probability of delay |
| Random Forest **Regressor** (×2) | Predicts delay duration and cost exposure |
| SHAP | Explains which factors drive each prediction |
| Rule-based scenario engine | Uses SHAP to prioritize which drivers to fix first |
| Gemini API Integration | Uses Gemini's AI model to provide recommended interventions |

The classifier outputs a risk percentage. SHAP then breaks that prediction down into per-feature contributions, showing whether each driver is currently increasing or decreasing risk. The scenario simulator uses those rankings to give progressive interventions (fix the top driver, fix the top two, fix the top three) and re-runs the classifier to estimate the resulting risk reduction. The AI model then uses the SHAP provided driver impacts to provide interventions to mitigate the risk percentage.

---

## Tech Stack

- **Python** — core application logic
- **Streamlit** — interactive dashboard frontend
- **scikit-learn** — Random Forest classifier and regressor models
- **SHAP** — explainable AI for driver attribution
- **pandas / numpy** — data handling and feature engineering
- **Gemini AI** - AI for interventions

---

## Project Structure

```
.
├── app.py                                      # Streamlit dashboard
├── generate_outcomes.py                        # Synthetic outcome data generator
├── construction_projects.csv                   # Source project data
├── construction_projects_with_outcomes.csv     # Training data (with synthetic outcomes)
└── assets
```

---

## Running Locally

### Install dependencies

```bash
pip install streamlit pandas scikit-learn shap numpy google-generativeai python-dotenv
```

### Set up Gemini API key (optional, enables AI recommendations)

Create a `.env` file in the project root with:
GEMINI_API_KEY=your_key_here

Get a free key at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey). Without this, the dashboard falls back to a rule-based recommendation engine.

### Launch the dashboard

```bash
streamlit run app.py
```

The dashboard opens in your browser at `http://localhost:8501`.

---

## Note on Data

The training dataset is fully synthetic: both the operational inputs and the delay/cost outcome labels were generated for this prototype. The inputs are designed to mirror the types of signals a real construction project would track (schedule progress, labor levels, material delays, inspection outcomes, budget utilization), and the outcomes were generated via a weighted formula calibrated on construction industry intuition. The architecture is built to plug into real historical project data once it's available — at which point the model would retrain on actual outcomes and the synthetic weights would no longer matter.
