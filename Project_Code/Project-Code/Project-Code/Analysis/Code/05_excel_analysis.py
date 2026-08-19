"""
05_excel_analysis.py
=====================
Builds an Excel workbook (openpyxl) demonstrating:
  - Cleaned data loaded into sheets
  - Conditional formatting (colour scales + highlight rules)
  - Formulas (AVERAGE, MAX, MIN, STDEV, correlation via CORREL, RANK)
  - Native Excel charts (column, line, scatter)
"""

import os
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.formatting.rule import ColorScaleRule, CellIsRule, FormulaRule
from openpyxl.chart import BarChart, ScatterChart, LineChart, Reference, Series
from openpyxl.utils import get_column_letter

# ============================================================================
# FILE PATHS
# ============================================================================

# Get the absolute path to the script directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Get the project root (parent directory of the Analysis folder)
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Set data directory
DATA_DIR = os.path.join(PROJECT_ROOT, "Data")

# Set Excel output directory
EXCEL_DIR = os.path.join(PROJECT_ROOT, "Excel")
os.makedirs(EXCEL_DIR, exist_ok=True)

# Output path for the Excel workbook
OUT_PATH = os.path.join(EXCEL_DIR, "SA_Digital_Labour_Analysis.xlsx")

# Optional: Print paths for debugging
print(f"Script directory: {SCRIPT_DIR}")
print(f"Project root: {PROJECT_ROOT}")
print(f"Data directory: {DATA_DIR}")
print(f"Excel output directory: {EXCEL_DIR}")
print(f"Output file: {OUT_PATH}")

# ============================================================================
# LOAD DATA
# ============================================================================

def safe_load_csv(file_path, description="file"):
    """
    Load a CSV file safely with error handling.
    """
    try:
        return pd.read_csv(file_path)
    except FileNotFoundError:
        raise SystemExit(
            f"\nERROR: {description} not found:\n{file_path}\n"
        )
    except Exception as e:
        raise SystemExit(
            f"\nERROR: Could not load {description}:\n{file_path}\n"
            f"Reason: {e}"
        )

print("\nLoading datasets...")

sa_unemp = safe_load_csv(
    os.path.join(DATA_DIR, "unemployment_sa.csv"),
    "unemployment_sa.csv"
)

sa_combined = safe_load_csv(
    os.path.join(DATA_DIR, "sa_combined_timeseries.csv"),
    "sa_combined_timeseries.csv"
)


print("All datasets loaded successfully.\n")

# ============================================================================
# SETUP WORKBOOK
# ============================================================================

wb = openpyxl.Workbook()

HEADER_FILL = PatternFill(start_color="1F4E5F", end_color="1F4E5F", fill_type="solid")
HEADER_FONT = Font(name="Arial", bold=True, color="FFFFFF", size=11)
TITLE_FONT = Font(name="Arial", bold=True, size=14, color="1F4E5F")
BODY_FONT = Font(name="Arial", size=10.5)
THIN = Side(style="thin", color="D9D9D9")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def style_header(ws, row, ncols):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = BORDER


def autosize(ws, ncols, min_w=10, max_w=42):
    for c in range(1, ncols + 1):
        col_letter = get_column_letter(c)
        max_len = max(
            [len(str(ws.cell(row=r, column=c).value or "")) for r in range(1, ws.max_row + 1)]
        )
        ws.column_dimensions[col_letter].width = min(max(max_len + 2, min_w), max_w)


# ---------------------------------------------------------------------------
# SHEET 1: SA Unemployment (1980-2029) with conditional formatting + formulas
# ---------------------------------------------------------------------------
ws1 = wb.active
ws1.title = "SA Unemployment"
ws1["A1"] = "South Africa Unemployment Rate, 1980-2029"
ws1["A1"].font = TITLE_FONT
ws1.merge_cells("A1:C1")

ws1.append([])
headers = ["Year", "Unemployment Rate (%)", "Is Forecast"]
ws1.append(headers)
style_header(ws1, 3, len(headers))

start_row = 4
for i, row in sa_unemp.iterrows():
    ws1.append([int(row["year"]), round(row["unemployment_rate"], 2),
                "Forecast" if row["is_forecast"] else "Actual"])
end_row = start_row + len(sa_unemp) - 1

for r in range(start_row, end_row + 1):
    for c in range(1, 4):
        ws1.cell(row=r, column=c).font = BODY_FONT
        ws1.cell(row=r, column=c).border = BORDER

# Conditional formatting: colour scale on unemployment rate (green=low, red=high)
rule = ColorScaleRule(
    start_type="min", start_color="63BE7B",
    mid_type="percentile", mid_value=50, mid_color="FFEB84",
    end_type="max", end_color="F8696B",
)
ws1.conditional_formatting.add(f"B{start_row}:B{end_row}", rule)

# Highlight rule: flag any year with unemployment > 30%
high_rule = CellIsRule(operator="greaterThan", formula=["30"],
                        fill=PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid"))
ws1.conditional_formatting.add(f"B{start_row}:B{end_row}", high_rule)

# Summary block using live formulas (not hardcoded)
summary_row = end_row + 2
ws1.cell(row=summary_row, column=1, value="Summary statistics (formulas)").font = Font(bold=True, name="Arial")
stats_labels = ["Average (%)", "Median (%)", "Max (%)", "Min (%)", "Std Dev (%)"]
stats_formulas = [
    f"=AVERAGE(B{start_row}:B{end_row})",
    f"=MEDIAN(B{start_row}:B{end_row})",
    f"=MAX(B{start_row}:B{end_row})",
    f"=MIN(B{start_row}:B{end_row})",
    f"=STDEV(B{start_row}:B{end_row})",
]
for i, (lbl, formula) in enumerate(zip(stats_labels, stats_formulas)):
    ws1.cell(row=summary_row + 1 + i, column=1, value=lbl).font = BODY_FONT
    ws1.cell(row=summary_row + 1 + i, column=2, value=formula).font = BODY_FONT
    ws1.cell(row=summary_row + 1 + i, column=2).number_format = "0.00"

# Native column chart
chart1 = BarChart()
chart1.type = "col"
chart1.title = "SA Unemployment Rate, 1980-2029"
chart1.y_axis.title = "Unemployment rate (%)"
chart1.x_axis.title = "Year"
chart1.height, chart1.width = 9, 20
data_ref = Reference(ws1, min_col=2, min_row=3, max_row=end_row)
cats_ref = Reference(ws1, min_col=1, min_row=start_row, max_row=end_row)
chart1.add_data(data_ref, titles_from_data=True)
chart1.set_categories(cats_ref)
chart1.legend = None
ws1.add_chart(chart1, "E3")

autosize(ws1, 3)

# ---------------------------------------------------------------------------
# SHEET 2: SA Internet Use Trend (2007-2017) with conditional formatting
# ---------------------------------------------------------------------------
ws2 = wb.create_sheet("SA Internet Use Trend")
ws2["A1"] = "South Africa: Individuals Using the Internet, 2007-2017"
ws2["A1"].font = TITLE_FONT
ws2.merge_cells("A1:C1")
ws2.append([])
ws2.append(["Year", "Internet Use (%)", "Unemployment Rate (%)"])
style_header(ws2, 3, 3)

start_row2 = 4
for _, row in sa_combined.iterrows():
    ws2.append([int(row["year"]), round(row["internet_use_pct"], 2), round(row["unemployment_rate"], 2)])
end_row2 = start_row2 + len(sa_combined) - 1

for r in range(start_row2, end_row2 + 1):
    for c in range(1, 4):
        ws2.cell(row=r, column=c).font = BODY_FONT
        ws2.cell(row=r, column=c).border = BORDER

data_bar_rule = ColorScaleRule(
    start_type="min", start_color="F8696B",
    mid_type="percentile", mid_value=50, mid_color="FFEB84",
    end_type="max", end_color="63BE7B",
)
ws2.conditional_formatting.add(f"B{start_row2}:B{end_row2}", data_bar_rule)

# Rank formula column: which year had the highest internet use
ws2.cell(row=3, column=4, value="Rank (by Internet Use)").fill = HEADER_FILL
ws2.cell(row=3, column=4).font = HEADER_FONT
ws2.cell(row=3, column=4).border = BORDER
for r in range(start_row2, end_row2 + 1):
    ws2.cell(row=r, column=4, value=f"=RANK(B{r},$B${start_row2}:$B${end_row2},0)")
    ws2.cell(row=r, column=4).font = BODY_FONT
    ws2.cell(row=r, column=4).border = BORDER

# Year-on-year growth formula column
ws2.cell(row=3, column=5, value="YoY Change (pp)").fill = HEADER_FILL
ws2.cell(row=3, column=5).font = HEADER_FONT
ws2.cell(row=3, column=5).border = BORDER
for r in range(start_row2, end_row2 + 1):
    if r == start_row2:
        ws2.cell(row=r, column=5, value="n/a")
    else:
        ws2.cell(row=r, column=5, value=f"=B{r}-B{r-1}")
        ws2.cell(row=r, column=5).number_format = "+0.00;-0.00"
    ws2.cell(row=r, column=5).font = BODY_FONT
    ws2.cell(row=r, column=5).border = BORDER

chart2 = LineChart()
chart2.title = "Internet Use vs Unemployment, South Africa 2007-2017"
chart2.y_axis.title = "Percent (%)"
chart2.x_axis.title = "Year"
chart2.height, chart2.width = 10, 20
data_ref2 = Reference(ws2, min_col=2, max_col=3, min_row=3, max_row=end_row2)
cats_ref2 = Reference(ws2, min_col=1, min_row=start_row2, max_row=end_row2)
chart2.add_data(data_ref2, titles_from_data=True)
chart2.set_categories(cats_ref2)
ws2.add_chart(chart2, "G3")

autosize(ws2, 5)


# ============================================================================
# SAVE WORKBOOK
# ============================================================================

wb.save(OUT_PATH)
print(f"\nWorkbook saved successfully: {OUT_PATH}")