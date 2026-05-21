import streamlit as st
import pandas as pd
import os
import json
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    from dotenv import load_dotenv
    import google.generativeai as genai
    load_dotenv()
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    if GEMINI_API_KEY:
        genai.configure(api_key=GEMINI_API_KEY)
        GEMINI_AVAILABLE = True
    else:
        GEMINI_AVAILABLE = False
except ImportError:
    GEMINI_AVAILABLE = False

st.set_page_config(page_title="Construction Risk Predictor", page_icon="assets/innovo-logo-bgremoved.png", layout="wide")

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    max-width: 1300px;
}
div[data-testid="stImage"] {
    margin-bottom: -1.5rem;
}
div[data-testid="stImage"] img {
    margin: 0;
}
h1 {
    padding-top: 0 !important;
    margin-top: 0 !important;
}
div[data-testid="stNumberInput"] {
    max-width: 180px;
}
div[data-testid="stNumberInput"] input {
    font-size: 16px;
    padding: 6px 8px;
}
.metric-card {
    border: 1px solid rgba(96, 165, 250, 0.22);
    padding: 28px;
    border-radius: 18px;
    background: radial-gradient(circle at top right, rgba(59, 130, 246, 0.18), transparent 35%), linear-gradient(135deg, #1f2937 0%, #111827 100%);
    color: white;
    min-height: 240px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.22);
}
.big-risk {
    font-size: 58px;
    font-weight: 900;
    margin-top: 10px;
    margin-bottom: 10px;
}
.small-text {
    color: #d1d5db;
    font-size: 15px;
    font-weight: 500;
}
.risk-pill {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    font-weight: 700;
    margin-top: 8px;
    color: white;
}
.risk-pill-high {
    background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%);
}
.risk-pill-medium {
    background: linear-gradient(135deg, #eab308 0%, #b45309 100%);
}
.risk-pill-low {
    background: linear-gradient(135deg, #16a34a 0%, #15803d 100%);
}
.big-risk-high {
    color: #ef4444;
}
.big-risk-medium {
    color: #eab308;
}
.big-risk-low {
    color: #22c55e;
}
.helper-card {
    border: 1px dashed rgba(255, 255, 255, 0.25);
    padding: 24px;
    border-radius: 16px;
    min-height: 220px;
    background: rgba(255, 255, 255, 0.03);
}
.insight-card {
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 16px;
    border-radius: 14px;
    margin-bottom: 10px;
}
.card-title {
    font-weight: 700;
    font-size: 16px;
    margin-bottom: 6px;
}
.card-detail {
    color: #9ca3af;
    font-size: 14px;
}
.section-card {
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 20px;
    border-radius: 18px;
    background: rgba(255, 255, 255, 0.035);
    margin-bottom: 16px;
}
.scenario-card {
    border: 1px solid rgba(96, 165, 250, 0.16);
    padding: 20px;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(31, 41, 55, 0.95), rgba(17, 24, 39, 0.95));
    text-align: center;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.18);
}
.scenario-label {
    color: #9ca3af;
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 8px;
}
.scenario-value {
    font-size: 38px;
    font-weight: 800;
}
.scenario-note {
    color: #9ca3af;
    font-size: 14px;
    margin-top: 12px;
}
.action-row {
    display: flex;
    gap: 14px;
    align-items: flex-start;
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 16px;
    border-radius: 14px;
    margin-bottom: 10px;
    background: rgba(255, 255, 255, 0.035);
}
.action-number {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    background: rgba(59, 130, 246, 0.2);
    color: #93c5fd;
    flex-shrink: 0;
}
.action-text {
    color: #d1d5db;
    font-size: 15px;
    line-height: 1.45;
}
.driver-card {
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 14px 16px;
    border-radius: 14px;
    margin-bottom: 8px;
    background: rgba(255, 255, 255, 0.03);
}
.ai-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
    color: white;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-left: 10px;
    vertical-align: middle;
}
</style>
""", unsafe_allow_html=True)

st.image("assets/innovo-logo-bgremoved.png", width=180)

st.title("Construction Project Risk Predictor")
st.caption("Predict delay risk based on schedule, labor, materials, inspections, and budget pressure.")


# DATA + MODEL SETUP
@st.cache_data
def load_data():
    return pd.read_csv("construction_projects_with_outcomes.csv")

df = load_data()

df["schedule_gap"] = df["planned_progress"] - df["actual_progress"]
df["labor_shortage_pct"] = ((df["labor_planned"] - df["labor_actual"]) / df["labor_planned"]) * 100
df["cost_pressure"] = df["budget_used"] - df["actual_progress"]

features = [
    "schedule_gap",
    "labor_shortage_pct",
    "material_delay_days",
    "inspection_failures",
    "cost_pressure"
]

feature_labels = {
    "schedule_gap": "Schedule Gap",
    "labor_shortage_pct": "Labor Shortage %",
    "material_delay_days": "Material Delay Days",
    "inspection_failures": "Inspection Failures",
    "cost_pressure": "Cost Pressure"
}

X = df[features]
y = df["delayed"]

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

y_delay = df["actual_delay_days"]
delay_regressor = RandomForestRegressor(n_estimators=200, random_state=42)
delay_regressor.fit(X, y_delay)

y_cost = df["actual_cost_exposure"]
cost_regressor = RandomForestRegressor(n_estimators=200, random_state=42)
cost_regressor.fit(X, y_cost)


# AI INTERVENTION GENERATOR
def generate_ai_interventions(project_state, shap_drivers, risk_pct, delay_days, cost_exposure):
    """Use Gemini to generate project-specific intervention recommendations."""

    drivers_text = "\n".join([
        f"- {d['Risk Driver']}: {d['Contribution %']}% contribution, {d['Effect on Risk']} risk"
        for _, d in shap_drivers.iterrows()
    ])

    prompt = f"""You are a construction project delay risk analyst. Generate 3-5 prioritized, actionable interventions for this project.

PROJECT STATE:
- Predicted delay risk: {risk_pct:.1f}%
- Predicted delay days: {delay_days}
- Predicted cost exposure: ${cost_exposure:,}
- Schedule gap: {project_state['schedule_gap']:.1f}%
- Labor shortage: {project_state['labor_shortage_pct']:.1f}%
- Material delay days: {int(project_state['material_delay_days'])}
- Inspection failures: {int(project_state['inspection_failures'])}
- Cost pressure: {project_state['cost_pressure']:.1f}

SHAP RISK DRIVERS (ranked by impact):
{drivers_text}

INSTRUCTIONS:
1. Focus only on drivers that are INCREASING risk
2. Prioritize by SHAP contribution magnitude
3. Each action must be specific, operational, and achievable in 1-2 weeks
4. Reference the actual numbers from the project state
5. Briefly justify why each action matters

Return ONLY valid JSON in this exact format (no markdown, no commentary):
[
  {{
    "priority": 1,
    "driver": "Driver Name",
    "action": "Specific action with concrete numbers and reasoning",
    "target": "Quantified target outcome"
  }}
]"""

    try:
        model_genai = genai.GenerativeModel("gemini-2.5-flash")
        response = model_genai.generate_content(prompt)

        # Clean up response: strip markdown fences if present
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        interventions = json.loads(text)
        return interventions, None
    except Exception as e:
        return None, str(e)


st.divider()

# LAYOUT: INPUTS (LEFT) + PREDICTION (RIGHT)

left, right = st.columns([1, 1.2])

with left:
    st.subheader("Project Inputs")

    c1, c2 = st.columns(2)

    with c1:
        planned_progress = st.number_input("Planned Progress (%)", 0.0, 100.0, 55.0, step=0.1)
        actual_progress = st.number_input("Actual Progress (%)", 0.0, 100.0, 43.0, step=0.1)
        budget_used = st.number_input("Budget Used (%)", 0.0, 100.0, 58.0, step=0.1)
        material_delay_days = st.number_input("Material Delay Days", 0, 365, 7)

    with c2:
        labor_planned = st.number_input("Planned Labor", 1, 2000, 120)
        labor_actual = st.number_input("Actual Labor", 0, 2000, 92)
        inspection_failures = st.number_input("Inspection Failures", 0, 20, 1)

    predict_button = st.button("Predict Delay Risk", use_container_width=True)

    if predict_button:
        st.divider()
        st.subheader("Project Summary")

        l1, l2 = st.columns(2)
        l1.metric("Schedule Gap", f"{planned_progress - actual_progress:.1f}%")
        l2.metric("Labor Shortage", f"{((labor_planned - labor_actual) / labor_planned) * 100:.1f}%")

        l3, l4 = st.columns(2)
        l3.metric("Material Delay", f"{material_delay_days} days")
        l4.metric("Inspection Failures", inspection_failures)

        st.metric("Cost Pressure", f"{budget_used - actual_progress:.1f}%")


# COMPUTE FEATURES + PREDICTIONS

schedule_gap = planned_progress - actual_progress
labor_shortage_pct = ((labor_planned - labor_actual) / labor_planned) * 100
cost_pressure = budget_used - actual_progress

new_project = pd.DataFrame([{
    "schedule_gap": schedule_gap,
    "labor_shortage_pct": labor_shortage_pct,
    "material_delay_days": material_delay_days,
    "inspection_failures": inspection_failures,
    "cost_pressure": cost_pressure
}])

risk = model.predict_proba(new_project)[0][1] * 100
estimated_delay_days = max(0, int(round(delay_regressor.predict(new_project)[0])))
estimated_cost_exposure = max(0, int(round(cost_regressor.predict(new_project)[0])))
estimated_daily_cost = estimated_cost_exposure / max(estimated_delay_days, 1)


# COMPUTE SHAP VALUES (used by both Risk Drivers panel AND scenarios)

shap_df = pd.DataFrame()

if SHAP_AVAILABLE:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(new_project)

    if isinstance(shap_values, list):
        project_shap_values = shap_values[1][0]
    elif len(shap_values.shape) == 3:
        project_shap_values = shap_values[0, :, 1]
    else:
        project_shap_values = shap_values[0]

    total_abs_shap = abs(project_shap_values).sum()

    if total_abs_shap > 0:
        contribution_pct = (100 * abs(project_shap_values) / total_abs_shap).round(1)
    else:
        contribution_pct = [0 for _ in project_shap_values]

    shap_df = pd.DataFrame({
        "Risk Driver": [feature_labels[feature] for feature in features],
        "Contribution %": contribution_pct,
        "Effect on Risk": ["Increases" if value > 0 else "Decreases" for value in project_shap_values]
    }).sort_values(by="Contribution %", ascending=False)

fallback_importance_df = pd.DataFrame({
    "Risk Driver": [feature_labels[feature] for feature in features],
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)


# RISK CLASSIFICATION

if risk >= 70:
    risk_label = "High Risk"
    risk_message = "This project is likely to be delayed."
    risk_class = "risk-pill-high"
    big_risk_class = "big-risk-high"
elif risk >= 40:
    risk_label = "Medium Risk"
    risk_message = "This project should be monitored closely."
    risk_class = "risk-pill-medium"
    big_risk_class = "big-risk-medium"
else:
    risk_label = "Low Risk"
    risk_message = "This project appears to be on track."
    risk_class = "risk-pill-low"
    big_risk_class = "big-risk-low"


# RIGHT COLUMN: PREDICTION + BUSINESS IMPACT + SHAP DRIVERS

with right:
    st.subheader("Prediction")

    if predict_button:
        st.markdown(f"""
        <div class="metric-card">
            <div class="small-text">Predicted Delay Risk</div>
            <div class="big-risk {big_risk_class}">{risk:.1f}%</div>
            <div class="risk-pill {risk_class}">{risk_label}</div>
            <div style="margin-top: 18px; padding: 12px 14px; border-radius: 12px; background: rgba(255, 255, 255, 0.06); font-size: 16px;">{risk_message}</div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        st.subheader("Business Impact Estimate")

        b1, b2, b3 = st.columns(3)
        b1.metric("Estimated Delay", f"{estimated_delay_days} days")
        b2.metric("Predicted Daily Cost", f"${estimated_daily_cost:,.0f}")
        b3.metric("Estimated Cost Exposure", f"${estimated_cost_exposure:,.0f}")

        st.caption("Delay days and cost exposure are predicted by a Random Forest regressor trained on historical project outcomes. Daily cost is derived from predicted cost ÷ predicted days.")

        st.divider()

        st.subheader("Risk Driver Contributions")

        if SHAP_AVAILABLE and not shap_df.empty:
            for _, row in shap_df.iterrows():
                st.markdown(f"""
                <div class="driver-card">
                    <b>{row['Risk Driver']}</b> — {row['Contribution %']}% contribution — {row['Effect on Risk']}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("Showing model-level feature importance instead of project-specific SHAP values.")
            fallback_importance_display = fallback_importance_df.copy()
            fallback_importance_display["Importance"] = (fallback_importance_display["Importance"] * 100).round(1)

            for _, row in fallback_importance_display.iterrows():
                st.markdown(f"""
                <div class="driver-card">
                    <b>{row['Risk Driver']}</b> — {row['Importance']}% model importance
                </div>
                """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="helper-card">
            <h3>Ready to predict</h3>
            <p>Enter project details on the left, then click <b>Predict Delay Risk</b>.</p>
            <p>The model will return a delay-risk percentage and show the main warning signs.</p>
        </div>
        """, unsafe_allow_html=True)

st.divider()

if not predict_button:
    st.stop()

# SHAP-PRIORITIZED SCENARIO SIMULATION
def apply_fix(project_row, feature_name):
    """Apply a realistic 60% correction to a single feature."""
    fixed = project_row.copy()

    if feature_name == "schedule_gap":
        fixed["schedule_gap"] = max(0, fixed["schedule_gap"] * 0.4)
    elif feature_name == "labor_shortage_pct":
        fixed["labor_shortage_pct"] = max(0, fixed["labor_shortage_pct"] * 0.4)
    elif feature_name == "material_delay_days":
        fixed["material_delay_days"] = max(0, fixed["material_delay_days"] * 0.4)
    elif feature_name == "inspection_failures":
        fixed["inspection_failures"] = 0
    elif feature_name == "cost_pressure":
        fixed["cost_pressure"] = max(0, fixed["cost_pressure"] * 0.4)

    return fixed

# Identify top risk drivers
label_to_feature = {v: k for k, v in feature_labels.items()}

if SHAP_AVAILABLE and not shap_df.empty:
    risk_increasing = shap_df[shap_df["Effect on Risk"] == "Increases"].copy()
    risk_increasing["feature_name"] = risk_increasing["Risk Driver"].map(label_to_feature)
    top_drivers = risk_increasing.head(3)["feature_name"].tolist()
else:
    top_drivers = fallback_importance_df.head(3)["Risk Driver"].map(label_to_feature).tolist()

# Build scenarios
scenarios = []
current_state = new_project.iloc[0].to_dict()

for i in range(1, min(4, len(top_drivers) + 1)):
    fixed_state = current_state.copy()
    drivers_fixed = top_drivers[:i]

    for driver in drivers_fixed:
        fixed_state = apply_fix(fixed_state, driver)

    scenario_df = pd.DataFrame([fixed_state])
    scenario_risk_pct = model.predict_proba(scenario_df)[0][1] * 100

    scenarios.append({
        "drivers_fixed": [feature_labels[d] for d in drivers_fixed],
        "risk": scenario_risk_pct,
        "reduction": risk - scenario_risk_pct
    })


# AI-GENERATED INTERVENTIONS (with rule-based fallback)

ai_interventions = None
ai_error = None

if GEMINI_AVAILABLE and not shap_df.empty:
    with st.spinner("Generating AI recommendations..."):
        ai_interventions, ai_error = generate_ai_interventions(
            project_state=new_project.iloc[0].to_dict(),
            shap_drivers=shap_df,
            risk_pct=risk,
            delay_days=estimated_delay_days,
            cost_exposure=estimated_cost_exposure
        )

# Rule-based fallback
recommended_actions = []

if schedule_gap > 10:
    recommended_actions.append("Recover schedule by adding short-term labor support or extending shifts on critical activities.")

if labor_shortage_pct > 20:
    target_labor = int(labor_actual + (labor_planned - labor_actual) * 0.5)
    recommended_actions.append(f"Increase actual labor from {labor_actual} to at least {target_labor} workers for the next two weeks.")

if material_delay_days > 5:
    target_material = max(0, int(material_delay_days * 0.4))
    recommended_actions.append(f"Escalate procurement and reduce material delay from {material_delay_days} days to {target_material} days through supplier follow-up or backup vendors.")

if inspection_failures > 0:
    recommended_actions.append("Run a quality-control check before the next inspection to reduce rework and approval delays.")

if cost_pressure > 10:
    recommended_actions.append("Review cost categories with the largest overruns and freeze non-critical spending until progress catches up.")

if len(recommended_actions) == 0:
    recommended_actions.append("Continue regular monitoring. No major intervention is currently required.")


# RENDER: RECOMMENDED INTERVENTION
if ai_interventions:
    st.markdown('<h3>Recommended Intervention <span class="ai-badge">AI-POWERED</span></h3>', unsafe_allow_html=True)
    st.markdown("""
    <div class="section-card">
        <div class="card-title">Priority Actions</div>
        <div class="card-detail">Recommendations are generated by Gemini, prioritized by SHAP risk-driver impact and tailored to this project's specific signals.</div>
    </div>
    """, unsafe_allow_html=True)

    for item in ai_interventions:
        st.markdown(f"""
        <div class="action-row">
            <div class="action-number">{item['priority']}</div>
            <div class="action-text">
                <b style="color: #93c5fd;">{item['driver']}</b><br>
                {item['action']}<br>
                <span style="color: #9ca3af; font-size: 13px; font-style: italic;">Target: {item['target']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
else:
    st.subheader("Recommended Intervention")
    st.markdown("""
    <div class="section-card">
        <div class="card-title">Priority Actions</div>
        <div class="card-detail">Recommended actions are generated from the project's strongest operational risk signals.</div>
    </div>
    """, unsafe_allow_html=True)

    if ai_error:
        st.caption(f"Note: AI recommendations unavailable ({ai_error}). Showing rule-based fallback.")
    elif not GEMINI_AVAILABLE:
        st.caption("Note: Gemini API key not configured. Showing rule-based fallback.")

    for index, action in enumerate(recommended_actions, start=1):
        st.markdown(f"""
        <div class="action-row">
            <div class="action-number">{index}</div>
            <div class="action-text">{action}</div>
        </div>
        """, unsafe_allow_html=True)


# RENDER: SHAP-PRIORITIZED SCENARIO SIMULATION
st.subheader("Scenario Simulation")

st.markdown("""
<div class="section-card">
    <div class="card-title">What-if management fixes the top risk drivers?</div>
    <div class="card-detail">Each scenario fixes the highest-impact SHAP drivers progressively. Corrections reflect realistic 2-week operational improvements (60% reduction per fixed driver).</div>
</div>
""", unsafe_allow_html=True)

if len(scenarios) > 0:
    cols = st.columns(len(scenarios))

    for i, (col, scenario) in enumerate(zip(cols, scenarios)):
        with col:
            drivers_list = ", ".join(scenario["drivers_fixed"])
            st.markdown(f"""
            <div class="scenario-card">
                <div class="scenario-label">Fix Top {i+1} Driver{'s' if i > 0 else ''}</div>
                <div class="scenario-value">{scenario['risk']:.1f}%</div>
                <div class="scenario-note">↓ {scenario['reduction']:.1f}% from current</div>
                <div class="scenario-note" style="margin-top: 10px; font-weight: 600; color: #d1d5db;">{drivers_list}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="section-card">
        <div class="card-title">Current Risk: {risk:.1f}%</div>
        <div class="card-detail">
            Scenarios above show how risk could drop if management focuses on the highest-impact SHAP drivers identified for this specific project. Drivers are prioritized by their measured contribution to risk, not by generic rules.
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.info("No risk-increasing drivers detected. Project is on track.")

st.divider()


# TRAINING DATA VIEWER
with st.expander("View Training Data"):
    st.dataframe(df, use_container_width=True)