import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Household Paycheck & Inflation Calculator", layout="wide")

# 1. Load baseline CSV and JSON parameters (cached for fast performance)
@st.cache_data
def load_model_data():
    base = pd.read_csv("baseline_by_band_tenure.csv", index_col=[0, 1, 2])
    with open("model_params.json") as f:
        params = json.load(f)
    return base, params["ELAST"], params["cuts"]

base, ELAST, cuts = load_model_data()

# 2. CPI Scenarios & Bridge Parameters from your notebook
BASE_YEAR = 2026

SCEN = {
    "urban": {
        "Low":     dict(food=(6.5, 5.0),  housing=(9.5, 6.0),   other=(8.0, 5.5)),
        "Central": dict(food=(8.0, 6.5),  housing=(11.0, 8.0),  other=(9.0, 7.0)),
        "High":    dict(food=(11.0, 9.0), housing=(14.5, 11.0), other=(11.5, 9.0)),
    },
    "rural": {
        "Low":     dict(food=(7.0, 5.5),  housing=(8.5, 5.5),   other=(7.5, 5.0)),
        "Central": dict(food=(8.5, 7.0),  housing=(10.0, 7.5),  other=(8.5, 6.5)),
        "High":    dict(food=(11.5, 9.5), housing=(13.5, 10.5), other=(11.0, 8.5)),
    }
}

CPI_YOY = {
    "urban": {"food": (4.3, 8.0), "housing": (5.5, 8.4), "other": (6.0, 9.5)},
    "rural": {"food": (6.9, 7.5), "housing": (1.2, 17.6), "other": (6.6, 9.8)}
}

BRIDGE = {reg: {k: (1 + a/100) * (1 + b/100) - 1 for k, (a, b) in d.items()} for reg, d in CPI_YOY.items()}
for reg in BRIDGE:
    BRIDGE[reg]["income"] = BRIDGE[reg]["other"]

# 3. Projection & Paycheck Functions
def project(Y0, F0, H0, O0, sc, eps_f, eps_h, wage=8.0, years=5):
    Y, F, H, O = Y0, F0, H0, O0
    sf, sh = F0 / (F0 + H0 + O0), H0 / (F0 + H0 + O0)
    eps_o = (1 - sf * eps_f - sh * eps_h) / (1 - sf - sh)
    rows = [dict(year=0, income=Y, food=F, housing=H)]
    for t in range(1, years + 1):
        k = (min(t, 5) - 1) / 4
        lin = lambda ab: (ab[0] + (ab[1] - ab[0]) * k) / 100
        pf, ph, po, g = lin(sc["food"]), lin(sc["housing"]), lin(sc["other"]), wage / 100
        pi = (F * pf + H * ph + O * po) / (F + H + O)
        r = (1 + g) / (1 + pi) - 1
        F *= (1 + pf) * (1 + eps_f * r)
        H *= (1 + ph) * (1 + eps_h * r)
        O *= (1 + po) * (1 + eps_o * r)
        Y *= (1 + g)
        rows.append(dict(year=t, income=Y, food=F, housing=H))
    o = pd.DataFrame(rows)
    o["food_share"] = o.food / o.income * 100
    o["housing_share"] = o.housing / o.income * 100
    o["both_share"] = o.food_share + o.housing_share
    return o

def paycheck(income, region="urban", tenure="renter", scenario="Central", wage=8.0, years=5):
    B = BRIDGE[region]
    inc_survey = income / (1 + B["income"])
    band = "Lower" if inc_survey < cuts[0] else "Middle" if inc_survey < cuts[1] else "Upper"
    r = base.loc[(region, band, tenure)]
    F, H, O = r.food * (1 + B["food"]), r.housing * (1 + B["housing"]), r.other * (1 + B["other"])
    Y = r.income * (1 + B["income"])
    s = income / Y
    ef, eh = ELAST[region]["food"], ELAST[region]["housing"]
    return project(income, F * s, H * s, O * s, SCEN[region][scenario], ef, eh, wage, years)

# 4. Streamlit UI Layout
st.title("Household Paycheck & Cost Share Calculator")
st.caption("Powered by PBS HIES 2024–25 Survey & SBP Inflation Projections")

with st.sidebar:
    st.header("Household Parameters")
    income = st.number_input("Monthly Income (PKR)", min_value=5000, max_value=5000000, value=60000, step=5000)
    region = st.selectbox("Region", ["urban", "rural"], format_func=str.title)
    tenure = st.selectbox("Tenure", ["renter", "owner"], format_func=str.title)
    scenario = st.selectbox("Inflation Scenario (for Table)", ["Low", "Central", "High"], index=1)
    wage = st.slider("Annual Wage Growth (%)", min_value=0.0, max_value=25.0, value=8.0, step=0.5)
    years = st.slider("Projection Horizon (Years)", min_value=1, max_value=15, value=5)

# 5. Summary Metrics
o = paycheck(income, region, tenure, scenario, wage, years)
o["calendar_year"] = BASE_YEAR + o["year"]
cols = ["calendar_year", "income", "food", "housing", "food_share", "housing_share", "both_share"]
display_df = o[cols].round(1)

final_year = display_df.iloc[-1]
col1, col2, col3, col4 = st.columns(4)
col1.metric(f"Projected Income ({int(final_year['calendar_year'])})", f"PKR {final_year['income']:,.0f}")
col2.metric("Food Share", f"{final_year['food_share']}%")
col3.metric("Housing Share", f"{final_year['housing_share']}%")
col4.metric("Combined Necessities", f"{final_year['both_share']}%")

# 6. Interactive Plotly Chart (from your notebook)
st.subheader(f"Projected Food & Housing Burden: PKR {income:,}/mo ({tenure.title()}, {wage}% Annual Raise)")
colors = {"Low": "#2a9d8f", "Central": "#264653", "High": "#e76f51"}
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        "Food Share — Urban (UCPI)", "Food Share — Rural (RCPI)",
        "Housing Share — Urban (UCPI)", "Housing Share — Rural (RCPI)"
    ),
    shared_xaxes=True,
    shared_yaxes="rows",
    vertical_spacing=0.12,
    horizontal_spacing=0.06
)

metrics = [("food_share", "food", "Food"), ("housing_share", "housing", "Housing")]
for row_idx, (share_col, pkr_col, label) in enumerate(metrics, start=1):
    for col_idx, reg in enumerate(["urban", "rural"], start=1):
        for name in SCEN[reg]:
            df_plot = paycheck(income, reg, tenure, name, wage, years)
            fig.add_trace(
                go.Scatter(
                    x=BASE_YEAR + df_plot.year,
                    y=df_plot[share_col],
                    mode="lines+markers",
                    name=name,
                    legendgroup=name,
                    showlegend=(row_idx == 1 and col_idx == 1),
                    line=dict(color=colors[name], width=3),
                    marker=dict(size=7),
                    customdata=df_plot[["income", pkr_col]],
                    hovertemplate=(
                        f"<b>%{{fullData.name}} Scenario (%{{x}})</b><br>"
                        f"{label} Share: <b>%{{y:.1f}}%</b><br>"
                        f"{label} Spend: PKR %{{customdata[1]:,.0f}}<br>"
                        f"Income: PKR %{{customdata[0]:,.0f}}<extra></extra>"
                    )
                ),
                row=row_idx, col=col_idx
            )

fig.update_layout(
    template="plotly_white",
    hovermode="x unified",
    height=620,
    legend=dict(title="Price Scenario", orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1)
)
fig.update_yaxes(title_text="Food (% of Pay)", row=1, col=1)
fig.update_yaxes(title_text="Housing (% of Pay)", row=2, col=1)
fig.update_xaxes(dtick=1)
fig.update_xaxes(title_text="Year", row=2, col=1)
fig.update_xaxes(title_text="Year", row=2, col=2)
st.plotly_chart(fig, use_container_width=True)

# 7. Data Table
st.subheader(f"Year-by-Year Breakdown ({region.title()} — {scenario} Scenario)")
st.dataframe(
    display_df.rename(columns={
        "calendar_year": "Year",
        "income": "Income (PKR)",
        "food": "Food (PKR)",
        "housing": "Housing (PKR)",
        "food_share": "Food Share (%)",
        "housing_share": "Housing Share (%)",
        "both_share": "Combined Share (%)"
    }),
    use_container_width=True,
    hide_index=True
)
