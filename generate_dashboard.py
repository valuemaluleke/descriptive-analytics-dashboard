import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

# 1. Generate Realistic 24-Month Commercial Dataset
np.random.seed(10)
months = pd.date_range("2025-01-01", periods=24, freq="ME")
marketing_spend = np.linspace(15000, 65000, 24) + np.random.normal(0, 3000, 24)
monthly_sales = 2.8 * marketing_spend + 18000 + np.random.normal(0, 9000, 24)

df = pd.DataFrame({
    "Month": months,
    "Marketing_Spend_ZAR": np.round(marketing_spend, 2),
    "Sales_Revenue_ZAR": np.round(monthly_sales, 2),
    "Channel": np.tile(["Direct", "Digital", "Partner"], 8)
})
df.to_csv("commercial_metrics.csv", index=False)

# 2. Statistical Correlation & OLS Linear Regression
slope, intercept, r_value, p_value, std_err = stats.linregress(
    df["Marketing_Spend_ZAR"], df["Sales_Revenue_ZAR"]
)
df["Predicted_Sales"] = intercept + slope * df["Marketing_Spend_ZAR"]

# 3. Build Multi-Panel Interactive Descriptive & Statistical Dashboard
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=(
        "Monthly Sales Revenue Trend (ZAR)",
        f"Marketing Spend vs. Revenue Regression (R² = {r_value**2:.3f}, p = {p_value:.4f})",
        "Revenue Distribution by Sales Channel",
        "Monthly Marketing Spend Frequency Distribution"
    )
)

# Panel 1: Time Series Trend
fig.add_trace(
    go.Scatter(x=df["Month"], y=df["Sales_Revenue_ZAR"], mode="lines+markers", name="Actual Revenue"),
    row=1, col=1
)

# Panel 2: Scatter + OLS Linear Regression Line
fig.add_trace(
    go.Scatter(x=df["Marketing_Spend_ZAR"], y=df["Sales_Revenue_ZAR"], mode="markers", name="Observed Months"),
    row=1, col=2
)
fig.add_trace(
    go.Scatter(x=df["Marketing_Spend_ZAR"], y=df["Predicted_Sales"], mode="lines", name="OLS Regression Fit"),
    row=1, col=2
)

# Panel 3: Boxplot Distribution by Channel
for ch in df["Channel"].unique():
    sub = df[df["Channel"] == ch]
    fig.add_trace(go.Box(y=sub["Sales_Revenue_ZAR"], name=ch), row=2, col=1)

# Panel 4: Histogram
fig.add_trace(
    go.Histogram(x=df["Marketing_Spend_ZAR"], name="Marketing Spend", nbinsx=8),
    row=2, col=2
)

fig.update_layout(
    height=820,
    title_text="Descriptive Analytics & Statistical Regression Dashboard",
    template="plotly_white",
    showlegend=True
)
fig.write_html("index.html")

# 4. Export Statistical Summary Report
summary = f"""# Statistical Modeling & Descriptive Analytics Summary

## Ordinary Least Squares (OLS) Linear Regression Results
- **Dependent Variable:** Monthly Sales Revenue (ZAR)
- **Independent Variable:** Marketing Spend (ZAR)
- **Slope (Marginal Return per R1 Spent):** R{slope:.2f}
- **Intercept:** R{intercept:,.2f}
- **Correlation Coefficient ($r$):** {r_value:.4f}
- **Coefficient of Determination ($R^2$):** {r_value**2:.4f}
- **Statistical Significance ($p$-value):** {p_value:.6e}
- **Standard Error:** {std_err:.4f}

## Descriptive Revenue Metrics
- **Mean Monthly Revenue:** R{df['Sales_Revenue_ZAR'].mean():,.2f}
- **Median Monthly Revenue:** R{df['Sales_Revenue_ZAR'].median():,.2f}
- **Standard Deviation:** R{df['Sales_Revenue_ZAR'].std():,.2f}
"""

with open("STATISTICAL_SUMMARY.md", "w", encoding="utf-8") as f:
    f.write(summary)

print("Dashboard (index.html) and STATISTICAL_SUMMARY.md generated successfully!")