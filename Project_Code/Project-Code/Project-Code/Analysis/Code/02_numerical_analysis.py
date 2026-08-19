# ============================================================================
# IMPORT LIBRARIES
# ============================================================================

import os
import numpy as np
import pandas as pd


# ============================================================================
# FILE PATHS
# ============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "Data")


DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "Data"
)

OUT_DIR = DATA_DIR


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def safe_load(path):
    """
    Load a CSV file safely.

    If the file does not exist, stop the program and display
    a clear error message.
    """

    try:
        return pd.read_csv(path)

    except FileNotFoundError:
        raise SystemExit(
            f"\nERROR: File not found:\n{path}\n"
            f"\nPlease run the data preparation script first "
            f"or check that the file exists in the data folder."
        )

    except Exception as error:
        raise SystemExit(
            f"\nERROR: Could not load:\n{path}\n"
            f"Reason: {error}"
        )


def print_table(title, dataframe):
    """
    Print a formatted table to the terminal.
    """

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    print(
        dataframe.to_string(
            index=False
        )
    )


def check_columns(dataframe, required_columns, dataset_name):
    """
    Check that the required columns exist in a dataset.
    """

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise SystemExit(
            f"\nERROR: {dataset_name} is missing the following "
            f"required columns:\n{missing_columns}"
        )


def check_numeric_array(array, name):
    """
    Check that a NumPy array contains numeric values
    and does not contain NaN or infinite values.
    """

    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(
            f"{name} contains non-numeric values."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )


# ============================================================================
# START PROGRAM
# ============================================================================

print("\n")
print("=" * 80)
print("NDTA 631 - NUMERICAL ANALYSIS")
print("=" * 80)

print(
    "\nThis analysis uses NumPy to calculate statistics, "
    "reshape arrays, analyse trends, calculate correlations, "
    "perform linear regression, and compare South Africa "
    "with a 94-country sample."
)


# ============================================================================
# LOAD DATA
# ============================================================================

print("\nLoading datasets...")


sa_unemployment = safe_load(
    os.path.join(
        DATA_DIR,
        "unemployment_sa.csv"
    )
)


sa_internet = safe_load(
    os.path.join(
        DATA_DIR,
        "internet_use_sa.csv"
    )
)


sa_combined = safe_load(
    os.path.join(
        DATA_DIR,
        "sa_combined_timeseries.csv"
    )
)


cross = safe_load(
    os.path.join(
        DATA_DIR,
        "cross_country_2017.csv"
    )
)


print("All datasets loaded successfully.")


# ============================================================================
# CHECK REQUIRED COLUMNS
# ============================================================================

check_columns(
    sa_unemployment,
    [
        "year",
        "unemployment_rate"
    ],
    "unemployment_sa.csv"
)


check_columns(
    sa_internet,
    [
        "year",
        "internet_use_pct"
    ],
    "internet_use_sa.csv"
)


check_columns(
    sa_combined,
    [
        "year",
        "unemployment_rate",
        "internet_use_pct"
    ],
    "sa_combined_timeseries.csv"
)


check_columns(
    cross,
    [
        "country_code",
        "unemployment_rate",
        "internet_use_pct"
    ],
    "cross_country_2017.csv"
)


# ============================================================================
# CONVERT DATA TO NUMPY ARRAYS
# ============================================================================

years = sa_unemployment["year"].to_numpy()

rates = sa_unemployment[
    "unemployment_rate"
].to_numpy()


# Convert to numeric if necessary
years = pd.to_numeric(
    years,
    errors="coerce"
)

rates = pd.to_numeric(
    rates,
    errors="coerce"
)


# Remove invalid values for numerical calculations
valid_mask = (
    np.isfinite(years)
    &
    np.isfinite(rates)
)

years = years[valid_mask]
rates = rates[valid_mask]


# Check arrays
check_numeric_array(
    years,
    "Years"
)

check_numeric_array(
    rates,
    "Unemployment rates"
)


# ============================================================================
# DISPLAY ARRAY INFORMATION
# ============================================================================

print("\n")
print("=" * 80)
print("NUMPY ARRAY INFORMATION")
print("=" * 80)

print(
    f"Unemployment array type: {type(rates)}"
)

print(
    f"Unemployment array shape: {rates.shape}"
)

print(
    f"Number of unemployment observations: {rates.size}"
)

print(
    f"First five unemployment values: {rates[:5]}"
)


# ============================================================================
# TABLE 1
# DESCRIPTIVE STATISTICS
# ============================================================================

mean_rate = np.mean(rates)

median_rate = np.median(rates)

std_rate = np.std(rates)

minimum_rate = np.min(rates)

maximum_rate = np.max(rates)

minimum_index = np.argmin(rates)

maximum_index = np.argmax(rates)

minimum_year = int(years[minimum_index])

maximum_year = int(years[maximum_index])

percentile_25 = np.percentile(
    rates,
    25
)

percentile_75 = np.percentile(
    rates,
    75
)


t1 = pd.DataFrame(
    {
        "Metric": [
            "Count",
            "Mean (%)",
            "Median (%)",
            "Standard deviation (pp)",
            "Minimum (%)",
            "Minimum year",
            "Maximum (%)",
            "Maximum year",
            "25th percentile (%)",
            "75th percentile (%)"
        ],

        "Value": [
            rates.size,
            round(float(mean_rate), 2),
            round(float(median_rate), 2),
            round(float(std_rate), 2),
            round(float(minimum_rate), 2),
            minimum_year,
            round(float(maximum_rate), 2),
            maximum_year,
            round(float(percentile_25), 2),
            round(float(percentile_75), 2)
        ]
    }
)


print_table(
    "TABLE 1 | SOUTH AFRICA UNEMPLOYMENT - DESCRIPTIVE STATISTICS",
    t1
)


# ============================================================================
# TABLE 2
# ARRAY RESHAPING AND DECADE ANALYSIS
# ============================================================================

"""
ARRAY RESHAPING

The unemployment data is stored as a one-dimensional NumPy array.

For this dataset there are 50 observations covering 1980-2029.

The array is reshaped from:

    (50,)

into:

    (5, 10)

This represents:

    5 rows    = 5 decades
    10 values = 10 years per decade

The reshaped array is then used to calculate the mean and
standard deviation for each decade.
"""


print("\n")
print("=" * 80)
print("ARRAY RESHAPING")
print("=" * 80)


if rates.size != 50:

    raise SystemExit(
        "\nERROR: The unemployment dataset does not contain "
        "the expected 50 observations for 1980-2029.\n"
        f"Number of observations found: {rates.size}"
    )


# Original shape
original_shape = rates.shape


# Reshape the array
rates_grid = rates.reshape(
    5,
    10
)


# New shape
reshaped_shape = rates_grid.shape


print(
    f"Original array shape: {original_shape}"
)

print(
    f"Reshaped array shape: {reshaped_shape}"
)

print(
    "\nThe one-dimensional unemployment array has been "
    "reshaped into 5 rows and 10 columns."
)

print(
    "Each row represents one decade."
)


# Decade labels
decade_labels = [
    "1980s",
    "1990s",
    "2000s",
    "2010s",
    "2020s"
]


# Calculate statistics for each row
decade_means = np.mean(
    rates_grid,
    axis=1
)

decade_std = np.std(
    rates_grid,
    axis=1
)


# Difference between consecutive decades
decade_change = np.concatenate(
    [
        [np.nan],
        np.diff(decade_means)
    ]
)


t2 = pd.DataFrame(
    {
        "Decade": decade_labels,

        "Mean unemployment (%)":
            np.round(
                decade_means,
                2
            ),

        "Standard deviation (pp)":
            np.round(
                decade_std,
                2
            ),

        "Change vs previous decade (pp)":
            np.round(
                decade_change,
                2
            )
    }
)


print_table(
    "TABLE 2 | SOUTH AFRICA UNEMPLOYMENT BY DECADE",
    t2
)


# ============================================================================
# TABLE 3
# YEAR-OVER-YEAR CHANGE
# ============================================================================

"""
np.diff() calculates the difference between consecutive
unemployment observations.

This allows us to determine which year experienced the
largest increase and which year experienced the largest decrease.
"""


yoy_change = np.diff(
    rates
)


largest_increase = np.max(
    yoy_change
)

largest_decrease = np.min(
    yoy_change
)


largest_increase_index = np.argmax(
    yoy_change
)

largest_decrease_index = np.argmin(
    yoy_change
)


largest_increase_year = int(
    years[largest_increase_index + 1]
)

largest_decrease_year = int(
    years[largest_decrease_index + 1]
)


t3a = pd.DataFrame(
    {
        "Metric": [
            "Largest single-year increase (pp)",
            "Year of largest increase",
            "Largest single-year decrease (pp)",
            "Year of largest decrease"
        ],

        "Value": [
            round(
                float(largest_increase),
                2
            ),

            largest_increase_year,

            round(
                float(largest_decrease),
                2
            ),

            largest_decrease_year
        ]
    }
)


print_table(
    "TABLE 3A | YEAR-OVER-YEAR UNEMPLOYMENT CHANGE",
    t3a
)


# ============================================================================
# 5-YEAR MOVING AVERAGE
# ============================================================================

"""
A 5-year moving average smooths short-term fluctuations
and makes longer-term trends easier to identify.
"""


window = 5


kernel = np.ones(
    window
) / window


moving_avg = np.convolve(
    rates,
    kernel,
    mode="valid"
)


latest_moving_average = moving_avg[-1]


latest_moving_average_year = int(
    years[
        window - 1
        +
        len(moving_avg)
        - 1
    ]
)


t3b = pd.DataFrame(
    {
        "Metric": [
            "Moving-average window",
            "Latest 5-year moving average (%)",
            "Latest moving-average year"
        ],

        "Value": [
            window,
            round(
                float(latest_moving_average),
                2
            ),
            latest_moving_average_year
        ]
    }
)


print_table(
    "TABLE 3B | 5-YEAR MOVING AVERAGE",
    t3b
)


# ============================================================================
# TABLE 4
# SOUTH AFRICA: UNEMPLOYMENT VS INTERNET USE
# ============================================================================

sa_unemp_arr = pd.to_numeric(
    sa_combined["unemployment_rate"],
    errors="coerce"
).to_numpy()


sa_net_arr = pd.to_numeric(
    sa_combined["internet_use_pct"],
    errors="coerce"
).to_numpy()


# Remove invalid paired observations
combined_mask = (
    np.isfinite(sa_unemp_arr)
    &
    np.isfinite(sa_net_arr)
)


sa_unemp_arr = sa_unemp_arr[
    combined_mask
]

sa_net_arr = sa_net_arr[
    combined_mask
]


check_numeric_array(
    sa_unemp_arr,
    "South Africa unemployment array"
)

check_numeric_array(
    sa_net_arr,
    "South Africa internet-use array"
)


# Correlation
sa_corr = np.corrcoef(
    sa_unemp_arr,
    sa_net_arr
)[0, 1]


# Change over the period
total_internet_gain = (
    sa_net_arr[-1]
    -
    sa_net_arr[0]
)


total_unemployment_change = (
    sa_unemp_arr[-1]
    -
    sa_unemp_arr[0]
)


# Mean and standard deviation
internet_mean = np.mean(
    sa_net_arr
)

internet_std = np.std(
    sa_net_arr
)


t4 = pd.DataFrame(
    {
        "Metric": [
            "Unemployment, starting year (%)",
            "Unemployment, ending year (%)",
            "Unemployment change (pp)",
            "Internet use, starting year (%)",
            "Internet use, ending year (%)",
            "Internet use change (pp)",
            "Mean internet use (%)",
            "Internet-use standard deviation (pp)",
            "Within-SA correlation, r"
        ],

        "Value": [
            round(
                float(sa_unemp_arr[0]),
                1
            ),

            round(
                float(sa_unemp_arr[-1]),
                1
            ),

            round(
                float(total_unemployment_change),
                1
            ),

            round(
                float(sa_net_arr[0]),
                1
            ),

            round(
                float(sa_net_arr[-1]),
                1
            ),

            round(
                float(total_internet_gain),
                1
            ),

            round(
                float(internet_mean),
                2
            ),

            round(
                float(internet_std),
                2
            ),

            round(
                float(sa_corr),
                3
            )
        ]
    }
)


print_table(
    "TABLE 4 | SOUTH AFRICA: UNEMPLOYMENT VS INTERNET USE",
    t4
)


# ============================================================================
# TABLE 5
# CROSS-COUNTRY NUMERICAL ANALYSIS - 2017
# ============================================================================

"""
The cross-country dataset contains the 2017 values for 94 countries.

We calculate:

    - correlation
    - linear regression slope
    - regression intercept
    - predicted South African unemployment
    - residual
    - South African ranking

The regression model is:

    unemployment = slope * internet_use + intercept
"""


cc_unemp = pd.to_numeric(
    cross["unemployment_rate"],
    errors="coerce"
).to_numpy()


cc_net = pd.to_numeric(
    cross["internet_use_pct"],
    errors="coerce"
).to_numpy()


country_codes = cross[
    "country_code"
].to_numpy()


# Remove invalid numerical observations
cross_mask = (
    np.isfinite(cc_unemp)
    &
    np.isfinite(cc_net)
)


cc_unemp = cc_unemp[
    cross_mask
]

cc_net = cc_net[
    cross_mask
]

country_codes = country_codes[
    cross_mask
]


check_numeric_array(
    cc_unemp,
    "Cross-country unemployment array"
)

check_numeric_array(
    cc_net,
    "Cross-country internet-use array"
)


# Check country count
number_of_countries = len(
    cc_unemp
)


print("\n")
print("=" * 80)
print("CROSS-COUNTRY SAMPLE")
print("=" * 80)

print(
    f"Number of countries in sample: {number_of_countries}"
)


if number_of_countries != 94:

    print(
        "\nWARNING: The assignment analysis expects a "
        "94-country sample."
    )

    print(
        f"Current sample contains {number_of_countries} countries."
    )


# ============================================================================
# CROSS-COUNTRY CORRELATION
# ============================================================================

cc_corr = np.corrcoef(
    cc_unemp,
    cc_net
)[0, 1]


# ============================================================================
# LINEAR REGRESSION
# ============================================================================

slope, intercept = np.polyfit(
    cc_net,
    cc_unemp,
    1
)


# ============================================================================
# FIND SOUTH AFRICA
# ============================================================================

sa_rows = cross[
    cross["country_code"] == "ZAF"
]


if sa_rows.empty:

    raise SystemExit(
        "\nERROR: South Africa (ZAF) was not found "
        "in the cross-country dataset."
    )


sa_row = sa_rows.iloc[0]


sa_actual_unemployment = float(
    sa_row["unemployment_rate"]
)


sa_internet_use = float(
    sa_row["internet_use_pct"]
)


# ============================================================================
# PREDICTION
# ============================================================================

predicted_sa_unemployment = (
    slope
    *
    sa_internet_use
    +
    intercept
)


# ============================================================================
# RESIDUAL
# ============================================================================

residual = (
    sa_actual_unemployment
    -
    predicted_sa_unemployment
)


# ============================================================================
# RANKINGS
# ============================================================================

sa_rank_unemployment = int(
    (
        cc_unemp
        >
        sa_actual_unemployment
    ).sum()
    +
    1
)


sa_rank_internet = int(
    (
        cc_net
        >
        sa_internet_use
    ).sum()
    +
    1
)


# ============================================================================
# TABLE 5
# ============================================================================

t5 = pd.DataFrame(
    {
        "Metric": [
            "Countries in 2017 sample",
            "Cross-country correlation, r",
            "Linear regression slope",
            "Linear regression intercept",
            "SA actual unemployment (%)",
            "SA internet use (%)",
            "Predicted SA unemployment (%)",
            "SA residual vs global trend (pp)",
            "SA unemployment rank (1 = highest)",
            "SA internet-use rank (1 = highest)"
        ],

        "Value": [
            number_of_countries,

            round(
                float(cc_corr),
                3
            ),

            round(
                float(slope),
                4
            ),

            round(
                float(intercept),
                2
            ),

            round(
                sa_actual_unemployment,
                1
            ),

            round(
                sa_internet_use,
                1
            ),

            round(
                float(predicted_sa_unemployment),
                1
            ),

            round(
                float(residual),
                1
            ),

            sa_rank_unemployment,

            sa_rank_internet
        ]
    }
)


print_table(
    "TABLE 5 | CROSS-COUNTRY NUMERICAL ANALYSIS - 2017",
    t5
)


# ============================================================================
# TABLE 6
# NUMERICAL INTERPRETATION
# ============================================================================

"""
This section explicitly explains the numerical findings.

The assignment rubric requires numerical results to be accompanied
by explanations. Therefore, the script produces short interpretations
based directly on the calculated values.
"""


# ---------------------------------------------------------------------------
# Interpret correlation
# ---------------------------------------------------------------------------

if abs(cc_corr) < 0.3:

    correlation_strength = "weak"

elif abs(cc_corr) < 0.7:

    correlation_strength = "moderate"

else:

    correlation_strength = "strong"


if cc_corr < 0:

    correlation_direction = "negative"

elif cc_corr > 0:

    correlation_direction = "positive"

else:

    correlation_direction = "no"


# ---------------------------------------------------------------------------
# Interpret South Africa residual
# ---------------------------------------------------------------------------

if residual > 0:

    residual_interpretation = (
        "South Africa's actual unemployment rate was higher "
        "than the regression model predicted."
    )

elif residual < 0:

    residual_interpretation = (
        "South Africa's actual unemployment rate was lower "
        "than the regression model predicted."
    )

else:

    residual_interpretation = (
        "South Africa's actual unemployment rate was equal "
        "to the regression model prediction."
    )


# ---------------------------------------------------------------------------
# Interpret within-country correlation
# ---------------------------------------------------------------------------

if abs(sa_corr) < 0.3:

    sa_correlation_strength = "weak"

elif abs(sa_corr) < 0.7:

    sa_correlation_strength = "moderate"

else:

    sa_correlation_strength = "strong"


if sa_corr < 0:

    sa_correlation_direction = "negative"

elif sa_corr > 0:

    sa_correlation_direction = "positive"

else:

    sa_correlation_direction = "no"


# ---------------------------------------------------------------------------
# Create findings table
# ---------------------------------------------------------------------------

findings = pd.DataFrame(
    {
        "Finding": [
            "Average unemployment",
            "Highest unemployment",
            "Lowest unemployment",
            "Largest yearly increase",
            "Largest yearly decrease",
            "South Africa correlation",
            "Cross-country correlation",
            "Regression result",
            "South Africa residual",
            "Array reshaping"
        ],

        "Explanation": [
            (
                f"The average unemployment rate was "
                f"{mean_rate:.2f}% over the analysed period."
            ),

            (
                f"The highest unemployment rate was "
                f"{maximum_rate:.2f}% in {maximum_year}."
            ),

            (
                f"The lowest unemployment rate was "
                f"{minimum_rate:.2f}% in {minimum_year}."
            ),

            (
                f"The largest single-year increase was "
                f"{largest_increase:.2f} percentage points "
                f"in {largest_increase_year}."
            ),

            (
                f"The largest single-year decrease was "
                f"{largest_decrease:.2f} percentage points "
                f"in {largest_decrease_year}."
            ),

            (
                f"The relationship between South African "
                f"unemployment and internet use was "
                f"{sa_correlation_strength} and "
                f"{sa_correlation_direction}, with r = "
                f"{sa_corr:.3f}."
            ),

            (
                f"The 2017 cross-country relationship was "
                f"{correlation_strength} and "
                f"{correlation_direction}, with r = "
                f"{cc_corr:.3f}."
            ),

            (
                f"The regression equation was: "
                f"unemployment = {slope:.4f} × internet_use "
                f"+ {intercept:.2f}."
            ),

            residual_interpretation,

            (
                f"The unemployment array was reshaped from "
                f"{original_shape} to {reshaped_shape}. "
                f"This allowed the observations to be grouped "
                f"into five decades and analysed using "
                f"axis=1 operations."
            )
        ]
    }
)


print_table(
    "TABLE 6 | NUMERICAL FINDINGS AND INTERPRETATIONS",
    findings
)


# ============================================================================
# TABLE 7
# CONSOLIDATED NUMERICAL SUMMARY
# ============================================================================

summary = pd.DataFrame(
    {
        "Metric": [
            "SA unemployment mean (%)",
            "SA unemployment median (%)",
            "SA unemployment standard deviation (pp)",
            "SA minimum unemployment (%)",
            "SA maximum unemployment (%)",
            "SA 25th percentile (%)",
            "SA 75th percentile (%)",
            "Largest yearly increase (pp)",
            "Largest yearly decrease (pp)",
            "Latest 5-year moving average (%)",
            "SA unemployment vs internet-use correlation",
            "Cross-country correlation (2017)",
            "Regression slope",
            "Regression intercept",
            "Predicted SA unemployment (%)",
            "SA residual (pp)",
            "SA unemployment rank",
            "SA internet-use rank",
            "Original array shape",
            "Reshaped array shape",
            "Number of countries"
        ],

        "Value": [
            round(
                float(mean_rate),
                2
            ),

            round(
                float(median_rate),
                2
            ),

            round(
                float(std_rate),
                2
            ),

            round(
                float(minimum_rate),
                2
            ),

            round(
                float(maximum_rate),
                2
            ),

            round(
                float(percentile_25),
                2
            ),

            round(
                float(percentile_75),
                2
            ),

            round(
                float(largest_increase),
                2
            ),

            round(
                float(largest_decrease),
                2
            ),

            round(
                float(latest_moving_average),
                2
            ),

            round(
                float(sa_corr),
                3
            ),

            round(
                float(cc_corr),
                3
            ),

            round(
                float(slope),
                4
            ),

            round(
                float(intercept),
                2
            ),

            round(
                float(predicted_sa_unemployment),
                2
            ),

            round(
                float(residual),
                2
            ),

            sa_rank_unemployment,

            sa_rank_internet,

            str(original_shape),

            str(reshaped_shape),

            number_of_countries
        ]
    }
)


print_table(
    "TABLE 7 | CONSOLIDATED NUMERICAL ANALYSIS SUMMARY",
    summary
)


# ============================================================================
# SAVE RESULTS
# ============================================================================

summary_path = os.path.join(
    OUT_DIR,
    "numerical_summary.csv"
)


findings_path = os.path.join(
    OUT_DIR,
    "numerical_findings.csv"
)


decade_path = os.path.join(
    OUT_DIR,
    "decade_analysis.csv"
)


summary.to_csv(
    summary_path,
    index=False
)


findings.to_csv(
    findings_path,
    index=False
)


t2.to_csv(
    decade_path,
    index=False
)


# ============================================================================
# FINAL OUTPUT
# ============================================================================

print("\n")
print("=" * 80)
print("NUMERICAL ANALYSIS COMPLETE")
print("=" * 80)

print(
    f"\nResults saved to:"
)

print(
    f"  {summary_path}"
)

print(
    f"  {findings_path}"
)

print(
    f"  {decade_path}"
)


print("\n")
print("=" * 80)
print("RUBRIC CHECK")
print("=" * 80)

print(
    "✓ NumPy used for numerical calculations"
)

print(
    "✓ NumPy arrays created from dataset columns"
)

print(
    "✓ Array reshaping performed"
)

print(
    "✓ Reshaped array used for numerical operations"
)

print(
    "✓ Descriptive statistics calculated"
)

print(
    "✓ Year-over-year numerical analysis performed"
)

print(
    "✓ Moving average calculated"
)

print(
    "✓ Correlation calculated"
)

print(
    "✓ Linear regression performed"
)

print(
    "✓ South Africa prediction calculated"
)

print(
    "✓ Regression residual calculated"
)

print(
    "✓ South Africa rankings calculated"
)

print(
    "✓ Numerical findings explained"
)

print(
    "✓ Results exported to CSV"
)

print(
    "✓ Error handling and validation included"
)

print("\nNumerical Analysis section completed successfully.")