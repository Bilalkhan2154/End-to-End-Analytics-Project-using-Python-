
"""
Analytics Project
End-to-end data cleaning, EDA, visualization and exports.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

INPUT_FILE = "Boof_Agency_Restaurant_Ad_Film_Client_Requests.csv"
OUTPUT_DIR = "analysis_output"
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# ---------------------- LOAD ----------------------
df = pd.read_csv(INPUT_FILE)
print("Original Shape:", df.shape)

# ---------------------- CLEAN ----------------------
df.drop_duplicates(inplace=True)

for c in df.select_dtypes(include="object"):
    df[c] = df[c].str.strip()

text_cols = ["City","Restaurant Type","Campaign Type","Status",
             "Target Audience","Location Type"]
for c in text_cols:
    if c in df.columns:
        df[c] = df[c].str.title()

df["Preferred Date"] = pd.to_datetime(df["Preferred Date"], errors="coerce")
df["Budget (USD)"] = pd.to_numeric(df["Budget (USD)"], errors="coerce")
df["Shoot Days"] = pd.to_numeric(df["Shoot Days"], errors="coerce")

df["Budget (USD)"] = df["Budget (USD)"].fillna(df["Budget (USD)"].median())
df["Shoot Days"] = df["Shoot Days"].fillna(df["Shoot Days"].median())

for c in df.select_dtypes(include="object"):
    df[c] = df[c].fillna("Unknown")

df["Month"] = df["Preferred Date"].dt.month_name()
df["Quarter"] = df["Preferred Date"].dt.quarter

def budget_cat(x):
    if x < 7000: return "Low"
    if x < 15000: return "Medium"
    return "High"

df["Budget Category"] = df["Budget (USD)"].apply(budget_cat)

df["Premium Project"] = np.where(
    (df["Drone"]=="Yes") &
    (df["Actors Required"]=="Yes"),
    "Yes","No"
)

# ---------------------- EXPORT CLEAN ----------------------
clean_path = os.path.join(OUTPUT_DIR,"Cleaned_Dataset.csv")
df.to_csv(clean_path,index=False)

# ---------------------- KPIs ----------------------
print("\n==== KPI ====")
print("Projects:",len(df))
print("Revenue:",df["Budget (USD)"].sum())
print("Average Budget:",round(df["Budget (USD)"].mean(),2))
print("Confirmed:",(df["Status"]=="Confirmed").sum())
print("Pending:",(df["Status"]=="Pending").sum())

# ---------------------- SUMMARY ----------------------
df.describe(include="all").to_csv(os.path.join(TABLE_DIR,"summary_statistics.csv"))

analyses = {
"campaign_revenue": df.groupby("Campaign Type")["Budget (USD)"].sum().sort_values(ascending=False),
"city_revenue": df.groupby("City")["Budget (USD)"].sum().sort_values(ascending=False),
"restaurant_revenue": df.groupby("Restaurant Type")["Budget (USD)"].sum().sort_values(ascending=False),
"campaign_avg_budget": df.groupby("Campaign Type")["Budget (USD)"].mean().sort_values(ascending=False),
"city_avg_budget": df.groupby("City")["Budget (USD)"].mean().sort_values(ascending=False),
"restaurant_avg_budget": df.groupby("Restaurant Type")["Budget (USD)"].mean().sort_values(ascending=False),
"status_count": df["Status"].value_counts(),
"drone_count": df["Drone"].value_counts(),
"editing_count": df["Editing Level"].value_counts(),
"actors_count": df["Actors Required"].value_counts(),
"monthly_projects": df["Month"].value_counts(),
"monthly_revenue": df.groupby("Month")["Budget (USD)"].sum()
}

for name,table in analyses.items():
    table.to_csv(os.path.join(TABLE_DIR,f"{name}.csv"))

# ---------------------- CHART HELPER ----------------------
def save_bar(series,title,file,xlabel="",ylabel="Value",horizontal=False):
    plt.figure(figsize=(8,5))
    if horizontal:
        series.sort_values().plot(kind="barh")
    else:
        series.plot(kind="bar")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR,file),dpi=300)
    plt.close()

save_bar(analyses["campaign_revenue"],"Revenue by Campaign","campaign_revenue.png",ylabel="Revenue")
save_bar(analyses["city_revenue"],"Revenue by City","city_revenue.png",horizontal=True,ylabel="Revenue")
save_bar(analyses["restaurant_revenue"],"Revenue by Restaurant Type","restaurant_revenue.png",horizontal=True,ylabel="Revenue")
save_bar(analyses["editing_count"],"Editing Level","editing_level.png",ylabel="Projects")
save_bar(analyses["monthly_projects"],"Projects by Month","monthly_projects.png",ylabel="Projects")

# Pie charts
for col,file in [("Status","status_pie.png"),("Drone","drone_pie.png"),("Actors Required","actors_pie.png")]:
    plt.figure(figsize=(6,6))
    df[col].value_counts().plot(kind="pie",autopct="%1.1f%%")
    plt.ylabel("")
    plt.title(col)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR,file),dpi=300)
    plt.close()

# Scatter
plt.figure(figsize=(7,5))
plt.scatter(df["Shoot Days"],df["Budget (USD)"])
plt.xlabel("Shoot Days")
plt.ylabel("Budget (USD)")
plt.title("Shoot Days vs Budget")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR,"shootdays_vs_budget.png"),dpi=300)
plt.close()

# Histogram
plt.figure(figsize=(7,5))
plt.hist(df["Budget (USD)"],bins=10)
plt.title("Budget Distribution")
plt.xlabel("Budget")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR,"budget_distribution.png"),dpi=300)
plt.close()

# Correlation
corr = df.corr(numeric_only=True)
corr.to_csv(os.path.join(TABLE_DIR,"correlation.csv"))

print("\nBusiness Insights:")
print("- Focus on campaign types with highest revenue.")
print("- Expand in highest revenue cities.")
print("- Premium projects command larger budgets.")
print("- Review pending projects for conversion opportunities.")
print("\nOutputs saved in:", OUTPUT_DIR)
