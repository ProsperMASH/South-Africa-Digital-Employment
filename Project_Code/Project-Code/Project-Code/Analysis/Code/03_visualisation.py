"""
03_visualisation.py
====================
Produces the visual story in three chart families, as requested:
  - Line chart   (trends over time)
  - Bar charts   (comparisons across categories/years)
  - Pie chart    (composition / share of a whole)

IMPORTANT: Every chart in this version uses SOUTH AFRICA DATA ONLY.
The previous BRICS / cross-country comparison chart has been replaced
with an SA-only grouped bar chart (unemployment vs internet use, by year),
so no other country ever appears on a chart.

All charts are labelled with titles, axis labels, units, and a legend
where more than one series is shown. South Africa is coloured consistently
(burnt orange) across every chart so it's always easy to spot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CHART_DIR = os.path.join(os.path.dirname(__file__), "..", "charts")
os.makedirs(CHART_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 200, "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.3, "grid.linestyle": "-",
})
PALETTE = {"sa": "#E4572E", "blue": "#3B6FA0", "grey": "#8C8C8C", "green": "#4C9A6A"}


def safe_load(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        raise SystemExit(f"ERROR: {path} not found - run 01_data_preparation.py first.")


# All inputs below are South-Africa-only extracts produced by 01_data_preparation.py
sa_combined = safe_load(f"{DATA_DIR}/sa_combined_timeseries.csv")      # SA, 2007-2017
sa_unemployment = safe_load(f"{DATA_DIR}/unemployment_sa.csv")        # SA, 1980-2029

# ===========================================================================
# CHART 1 - LINE CHART: South Africa, unemployment vs internet use, 2007-2017
# ===========================================================================
fig, ax1 = plt.subplots(figsize=(9, 5.5))

ax1.plot(sa_combined.year, sa_combined.unemployment_rate, marker="o",
         color=PALETTE["sa"], linewidth=2.5, label="Unemployment rate")
ax1.set_xlabel("Year")
ax1.set_ylabel("Unemployment rate (% of labour force)", color=PALETTE["sa"])
ax1.tick_params(axis="y", labelcolor=PALETTE["sa"])
ax1.set_ylim(0, 40)

ax2 = ax1.twinx()
ax2.plot(sa_combined.year, sa_combined.internet_use_pct, marker="s",
         color=PALETTE["blue"], linewidth=2.5, linestyle="--", label="Internet use")
ax2.set_ylabel("Individuals using the internet (% of population)", color=PALETTE["blue"])
ax2.tick_params(axis="y", labelcolor=PALETTE["blue"])
ax2.set_ylim(0, 100)
ax2.grid(False)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False)

plt.title("South Africa: Unemployment and Internet Use, 2007-2017")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/01_line_sa_trends.png")
plt.close()
print("Saved 01_line_sa_trends.png (South Africa only)")

# ===========================================================================
# CHART 2 - BAR CHART: South Africa unemployment by decade
# ===========================================================================
rates = sa_unemployment.unemployment_rate.to_numpy().reshape(5, 10)
decade_labels = ["1980s", "1990s", "2000s", "2010s", "2020s"]
decade_means = rates.mean(axis=1)

fig, ax = plt.subplots(figsize=(8, 5.5))
colors = [PALETTE["grey"]] * 4 + [PALETTE["sa"]]
bars = ax.bar(decade_labels, decade_means, color=colors, edgecolor="black", linewidth=0.6)
for bar, val in zip(bars, decade_means):
    ax.annotate(f"{val:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold")
ax.set_ylabel("Average unemployment rate (%)")
ax.set_xlabel("Decade")
ax.set_ylim(0, 40)
plt.title("South Africa: Average Unemployment Rate by Decade\n(2020s bar includes IMF 2023-2029 forecasts)")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/02_bar_sa_decades.png")
plt.close()
print("Saved 02_bar_sa_decades.png (South Africa only)")

# ===========================================================================
# CHART 3 - BAR CHART (replaces the old BRICS/cross-country chart):
# South Africa, unemployment vs internet use, side-by-side by year
# ===========================================================================
x = np.arange(len(sa_combined))
width = 0.38
fig, ax = plt.subplots(figsize=(9, 5.5))
bars1 = ax.bar(x - width/2, sa_combined.unemployment_rate, width,
                label="Unemployment rate (%)", color=PALETTE["sa"],
                edgecolor="black", linewidth=0.5)
bars2 = ax.bar(x + width/2, sa_combined.internet_use_pct, width,
                label="Internet use (%)", color=PALETTE["blue"],
                edgecolor="black", linewidth=0.5, alpha=0.9)
for bars in (bars1, bars2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(sa_combined.year.astype(int))
ax.set_xlabel("Year")
ax.set_ylabel("Percent (%)")
ax.set_ylim(0, 100)
ax.legend(frameon=False)
plt.title("South Africa: Unemployment vs Internet Use by Year, 2007-2017")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/03_bar_sa_yearly_comparison.png")
plt.close()
print("Saved 03_bar_sa_yearly_comparison.png (South Africa only)")

# ===========================================================================
# CHART 4 - PIE CHART: South Africa, online vs offline population, 2017
# ===========================================================================
sa_2017 = sa_combined[sa_combined.year == 2017].iloc[0]
online_pct = sa_2017.internet_use_pct
offline_pct = 100 - online_pct

fig, ax = plt.subplots(figsize=(7, 7))
wedges, texts, autotexts = ax.pie(
    [online_pct, offline_pct],
    labels=["Uses the internet", "Does not use the internet"],
    autopct="%1.1f%%",
    colors=[PALETTE["blue"], "#D9D9D9"],
    startangle=90,
    explode=(0.04, 0),
    wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    textprops={"fontsize": 11},
)
for autotext in autotexts:
    autotext.set_color("white")
    autotext.set_fontweight("bold")
    autotext.set_fontsize(13)
plt.title("South Africa: Share of Population Using the Internet, 2017")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/04_pie_sa_internet_share.png")
plt.close()
print("Saved 04_pie_sa_internet_share.png (South Africa only)")

print("\nAll charts saved to", CHART_DIR)
print("Every chart uses South Africa data exclusively - no other country appears on any chart.")
