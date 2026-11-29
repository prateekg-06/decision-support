"""
Generates notebooks/analysis.ipynb with clean cells and documentation.
"""
import json
from pathlib import Path

def create_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.12.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    def add_md(source):
        lines = [line + "\n" for line in source.strip().split("\n")]
        # remove trailing newline on last line
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": lines
        })

    def add_code(source):
        lines = [line + "\n" for line in source.strip().split("\n")]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines
        })

    # Cell 1: Markdown Title
    add_md("""# Exploratory Data Analysis: California Housing Dataset
**Project:** End-to-End ML Decision Support System (Cognetix Level 6, Project 1)  
**Objective:** Explore the data distributions, understand missing values, examine the target capping caveat, analyze spatial price patterns, and identify key drivers of home values to inform our feature engineering and modeling pipeline.""")

    # Cell 2: Code - Imports & Setup
    add_code("""import sys
from pathlib import Path
import os
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configure visual style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11

# Add project root to sys.path so we reuse modular src components
project_root = Path("..").resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import FIGURES_DIR, TARGET_CAP_VALUE, CAUTION_PRICE_THRESHOLD
from src.data import load_housing, load_city_reference, validate_schema

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
print("Environment and modules successfully imported.")""")

    # Cell 3: Markdown - Section 1
    add_md("""## 1. Data Ingestion & Schema Verification
We use our production loader `load_housing()` and validate the dataset using `validate_schema()`. This ensures consistent schema enforcement between EDA and serving.""")

    # Cell 4: Code - Load & Validate
    add_code("""df = load_housing()
report = validate_schema(df)
print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Validation report: {report}")
df.head()""")

    # Cell 5: Markdown - Data Types and Missing Values
    add_md("""### Data Types and Missing Values
Let us inspect column dtypes and identify columns with missing data.""")

    # Cell 6: Code - Info and Null Analysis
    add_code("""# Overview of data types and non-null counts
df.info()

# Detailed null count and percentage
null_counts = df.isnull().sum()
null_percent = (null_counts / len(df)) * 100
missing_df = pd.DataFrame({'Missing_Count': null_counts, 'Missing_Percent': null_percent})
missing_df[missing_df['Missing_Count'] > 0]""")

    # Cell 7: Markdown - Takeaway on Missing Values
    add_md("""**Key Observation:** Only `total_bedrooms` has missing values (207 rows, or ~1.00% of the dataset).  
*Pipeline Decision:* In Task 3, we will use median imputation inside a `ColumnTransformer` (fit strictly on training folds) to handle these missing values without data leakage.""")

    # Cell 8: Code - Summary Statistics
    add_code("""# Summary statistics for numeric features
df.describe().T""")

    # Cell 9: Markdown - Section 2
    add_md("""## 2. Feature Distributions & Target Capping Caveat
Let us examine the distribution of all numerical features, with special attention to `median_house_value`.""")

    # Cell 10: Code - Feature Histograms
    add_code("""df.hist(bins=40, figsize=(16, 12), color='steelblue', edgecolor='black', grid=True)
plt.suptitle('Distributions of Numerical Features', fontsize=16, y=1.02)
plt.tight_layout()
plt.show()""")

    # Cell 11: Markdown - Target Cap Analysis
    add_md("""### Analysis of the $500,001 Target Cap
In the 1990 California census data, `median_house_value` was artificially capped at **$500,001**.
Any block group where the true median exceeded $500,000 was recorded as $500,001. We must verify the extent of this cap.""")

    # Cell 12: Code - Target Cap Analysis
    add_code("""capped_count = (df['median_house_value'] >= TARGET_CAP_VALUE).sum()
capped_pct = (capped_count / len(df)) * 100
print(f"Blocks capped at $500,001: {capped_count} ({capped_pct:.2f}% of the dataset)")

# Detailed distribution plot of target
plt.figure(figsize=(10, 5))
sns.histplot(df['median_house_value'], bins=50, kde=True, color='teal')
plt.axvline(TARGET_CAP_VALUE, color='crimson', linestyle='--', linewidth=2, 
            label=f'Target Cap: ${TARGET_CAP_VALUE:,.0f} ({capped_pct:.1f}%)')
plt.axvline(CAUTION_PRICE_THRESHOLD, color='orange', linestyle=':', linewidth=2, 
            label=f'Caution Threshold: ${CAUTION_PRICE_THRESHOLD:,.0f}')
plt.title('Distribution of Median House Value (Highlighting Census Cap)', fontsize=14, fontweight='bold')
plt.xlabel('Median House Value ($)', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.legend(frameon=True)
plt.tight_layout()
plt.show()""")

    # Cell 13: Markdown - Takeaway on Target Cap
    add_md("""**Interview / Business Takeaway on Data Capping:**
- Approximately 965 block groups (4.68%) are capped at $500,001.
- In regression modeling, the model will struggle to predict values above $500,000 because the training data contains an artificial upper boundary.
- For business decision support: when our model predicts prices near or above our caution threshold ($480,000), we must flag to users that the true market price may be higher due to the historical census ceiling.""")

    # Cell 14: Markdown - Section 3
    add_md("""## 3. Categorical Feature Analysis (`ocean_proximity`)
`ocean_proximity` is the only categorical variable in the dataset. Let us inspect its distribution and its relationship with house prices.""")

    # Cell 15: Code - Categorical Analysis
    add_code("""# Category counts and average price per category
ocean_stats = df.groupby('ocean_proximity')['median_house_value'].agg(['count', 'mean', 'median', 'std']).sort_values('median', ascending=False)
display(ocean_stats)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Subplot 1: Frequency count
sns.countplot(data=df, x='ocean_proximity', order=ocean_stats.index, palette='Blues_r', ax=axes[0])
axes[0].set_title('Block Groups by Ocean Proximity', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Ocean Proximity', fontsize=11)
axes[0].set_ylabel('Number of Block Groups', fontsize=11)

# Subplot 2: Price distribution by category
sns.boxplot(data=df, x='ocean_proximity', y='median_house_value', order=ocean_stats.index, palette='Blues_r', ax=axes[1])
axes[1].axhline(TARGET_CAP_VALUE, color='crimson', linestyle='--', alpha=0.7, label='Cap ($500k)')
axes[1].set_title('House Value Distribution by Ocean Proximity', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Ocean Proximity', fontsize=11)
axes[1].set_ylabel('Median House Value ($)', fontsize=11)
axes[1].legend()

plt.tight_layout()
plt.show()""")

    # Cell 16: Markdown - Takeaways on Ocean Proximity
    add_md("""**Takeaways on Ocean Proximity:**
- `INLAND` homes have drastically lower values (median ~$108k) compared to `<1H OCEAN` (~$214k), `NEAR OCEAN` (~$229k), and `NEAR BAY` (~$247k).
- `ISLAND` properties have the highest median value (~$414k) but represent only 5 blocks in the entire dataset.
- *Pipeline Decision:* One-hot encoding `ocean_proximity` with `handle_unknown='ignore'` is essential for linear and tree-based models.""")

    # Cell 17: Markdown - Section 4
    add_md("""## 4. Geographic Analysis (Spatial Price Patterns)
Location is a major determinant of real estate value. Let us plot a scatter map of California with coordinates colored by house values and sized by population.""")

    # Cell 18: Code - Geographic Scatter Plot
    add_code("""plt.figure(figsize=(11, 8))
geo_scatter = plt.scatter(
    df['longitude'], 
    df['latitude'], 
    alpha=0.4,
    s=df['population'] / 100, 
    c=df['median_house_value'], 
    cmap=plt.get_cmap('jet')
)

cbar = plt.colorbar(geo_scatter)
cbar.set_label('Median House Value ($)', fontsize=12)
cbar.ax.yaxis.set_major_formatter('${x:,.0f}')

plt.title('California Housing Prices by Geographic Location\\n(Circle size = Population density, Color = House value)', 
          fontsize=14, fontweight='bold')
plt.xlabel('Longitude', fontsize=12)
plt.ylabel('Latitude', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

# Save figure 1 of 3 required reports
geo_plot_path = FIGURES_DIR / "california_housing_geo.png"
plt.tight_layout()
plt.savefig(geo_plot_path, dpi=300)
print(f"Saved: {geo_plot_path}")
plt.show()""")

    # Cell 19: Markdown - Geographic Takeaways
    add_md("""**Geographic Takeaways:**
1. High-value clusters (red and yellow points) are concentrated around major coastal metropolitan areas:
   - San Francisco / Silicon Valley (Bay Area)
   - Los Angeles / Orange County / San Diego
2. Central Valley and inland communities show consistently lower values (blue points), even in populated towns.
3. This strong spatial pattern demonstrates why distance to major employment/urban centers (`dist_to_nearest_major_city`) will be a high-leverage engineered feature.""")

    # Cell 20: Markdown - Section 5
    add_md("""## 5. Correlation Analysis
Let us compute the linear correlation matrix for all numeric features with the target variable `median_house_value`.""")

    # Cell 21: Code - Correlation Heatmap
    add_code("""# Compute correlation matrix
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numeric_cols].corr()

# Rank correlations with median_house_value
target_corr = corr_matrix['median_house_value'].sort_values(ascending=False)
print("Correlations with median_house_value:")
print(target_corr)

# Generate Heatmap
plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix, 
    mask=mask, 
    annot=True, 
    fmt=".2f", 
    cmap='coolwarm', 
    vmin=-1, 
    vmax=1, 
    linewidths=0.5,
    cbar_kws={'label': 'Pearson Correlation'}
)
plt.title('Correlation Heatmap of Numerical Features', fontsize=14, fontweight='bold')

# Save figure 2 of 3 required reports
heatmap_path = FIGURES_DIR / "correlation_heatmap.png"
plt.tight_layout()
plt.savefig(heatmap_path, dpi=300)
print(f"Saved: {heatmap_path}")
plt.show()""")

    # Cell 22: Markdown - Section 6
    add_md("""## 6. Deep Dive: Median Income vs. House Value
`median_income` exhibits the strongest linear relationship with `median_house_value` ($r \approx 0.69$). Let us inspect this relationship in detail.""")

    # Cell 23: Code - Income vs Price Scatter Plot
    add_code("""plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df, 
    x='median_income', 
    y='median_house_value', 
    alpha=0.25, 
    color='royalblue', 
    edgecolor=None
)
plt.axhline(TARGET_CAP_VALUE, color='crimson', linestyle='--', linewidth=1.5, label='Target Cap ($500,001)')

# Fit a trendline to visualize linearity
sns.regplot(
    data=df, 
    x='median_income', 
    y='median_house_value', 
    scatter=False, 
    color='darkred', 
    line_kws={'label': 'Linear Trend', 'linewidth': 2}
)

plt.title('Median Income vs. Median House Value\\n(Demonstrating Primary Price Driver & $500k Cap Line)', 
          fontsize=14, fontweight='bold')
plt.xlabel('Median Income ($10,000s)', fontsize=12)
plt.ylabel('Median House Value ($)', fontsize=12)
plt.legend(frameon=True)

# Save figure 3 of 3 required reports
income_plot_path = FIGURES_DIR / "income_vs_price.png"
plt.tight_layout()
plt.savefig(income_plot_path, dpi=300)
print(f"Saved: {income_plot_path}")
plt.show()""")

    # Cell 24: Markdown - Section 7
    add_md("""## 7. Multi-Source Integration: Major City Coordinates
As required by the handbook (integrating multiple data sources without data leakage), we inspect `data/city_reference.csv`.  
This static reference data provides coordinates for the 8 largest metropolitan and regional hubs in California.""")

    # Cell 25: Code - City Reference Preview
    add_code("""city_ref = load_city_reference()
display(city_ref)

print(f"Number of reference cities: {len(city_ref)}")
print("Cities loaded:", city_ref['city'].tolist())""")

    # Cell 26: Markdown - Summary & Takeaways
    add_md("""## 8. Summary of Key Takeaways for Modeling

### 1. Primary Price Drivers
- **Median Income:** By far the strongest predictor ($r = 0.69$). As area income rises, home values increase almost linearly.
- **Ocean Proximity / Location:** Coastal properties (`NEAR BAY`, `<1H OCEAN`, `NEAR OCEAN`) command massive premiums over `INLAND` properties.
- **Urban Hubs:** High values cluster tightly in the San Francisco Bay Area and Greater Los Angeles / San Diego.

### 2. Data Nuances & Caveats
- **Target Cap ($500,001):** Clear horizontal band of ~965 capped block groups. Our model will naturally underpredict properties truly worth > $500k. Our business rule layer will handle this with the $480k caution flag.
- **Missing Values:** Exactly 207 values missing in `total_bedrooms`. Will be imputed via median imputer inside the pipeline.
- **Skewed Raw Counts:** `total_rooms`, `total_bedrooms`, `population`, and `households` represent census tract totals, not per-home metrics.

### 3. Feature Engineering Roadmap (Task 3)
Based on these findings, we will engineer the following derived features:
1. `rooms_per_household = total_rooms / households` (indicates average home size)
2. `bedrooms_per_room = total_bedrooms / total_rooms` (indicates home density/proportion of bedrooms)
3. `population_per_household = population / households` (indicates family / household crowding)
4. `dist_to_nearest_major_city` using Haversine distance from tract coordinates to reference cities.""")

    out_path = Path("notebooks/analysis.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Notebook successfully written to {out_path}")

if __name__ == "__main__":
    create_notebook()
