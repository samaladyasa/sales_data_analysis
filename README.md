# Sales Data Analysis Using Python

**Codomax Digital Solutions — AI/ML Internship (Task 2)**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.0-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?style=flat&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10-11557C?style=flat)

I built this project as **Task 2 of the AI/ML Internship at Codomax Digital Solutions** to analyze a full year of retail electronics and office tech sales across 12 monthly CSV files. Starting from 20,199 raw rows containing missing values, repeated headers, duplicates, and invalid types, I implemented a reproducible cleaning, feature engineering, and visualization pipeline in Python to uncover seasonal trends, regional performance, pricing dynamics, peak shopping hours, and cross-sell product bundles.

## Objectives

- Analyze a multi-month retail sales dataset to identify revenue trends, product performance, and actionable business insights.
- Import and combine 12 monthly CSV files into a unified DataFrame using Pandas.
- Clean messy records by handling missing values, removing repeated headers and duplicates, and enforcing numeric and datetime types.
- Analyze monthly sales, regional city performance, top-selling products, price-quantity relationships, hourly order patterns, and frequent product pairs with Matplotlib visualizations.
- Apply Python, Pandas, NumPy, and Matplotlib in both a standalone script and a Google Colab-compatible Jupyter notebook.
- Deliver an original, reproducible analysis with exported summary tables, charts, and a cleaned dataset.

## Tools and Technologies

| Tool / Library | Purpose |
| :--- | :--- |
| **Python 3.11** | Core programming language for data generation and analysis scripts |
| **Pandas** | Multi-file CSV ingestion, data cleaning, grouping, and feature engineering |
| **NumPy** | Vectorized revenue calculations, conditional tiering (`np.where`), and percentile metrics |
| **Matplotlib** | Publication-style bar, horizontal bar, line, and dual-axis charts |
| **Jupyter Notebook** | Interactive walkthrough compatible with local Jupyter and Google Colab |

## Dataset Description

The dataset models one full year (2025) of consumer electronics and home-office orders across 12 monthly CSV files stored in `data/raw/`. It is built reproducibly with a fixed random seed (`42`) via `src/generate_data.py` and covers 12 products across 4 categories (`Audio`, `Computing`, `Accessories`, and `Smart Home`) and 9 U.S. cities.

- **Raw Volume:** 20,199 rows across 12 monthly CSV files (`sales_2025_01_january.csv` through `sales_2025_12_december.csv`)
- **Cleaned Volume:** 19,629 valid line items representing 16,952 unique orders and 26,899 units sold

### Data Dictionary

| Column | Type | Description |
| :--- | :--- | :--- |
| `Order ID` | String | Unique identifier for each customer order (shared across multi-item orders) |
| `Product` | String | Name of the purchased item (12 distinct products) |
| `Category` | String | Product category (`Audio`, `Computing`, `Accessories`, `Smart Home`) |
| `Quantity Ordered` | Integer | Number of units purchased in the line item |
| `Price Each` | Float | Unit price in USD |
| `Order Date` | Datetime | Timestamp of the order (`YYYY-MM-DD HH:MM:SS`) |
| `Purchase Address` | String | Full street, city, state, and ZIP code |
| `Month` | Integer | Engineered numeric month (`1` to `12`) |
| `Month Name` | String | Engineered three-letter month abbreviation (`Jan` to `Dec`) |
| `Hour` | Integer | Engineered hour of day (`0` to `23`) |
| `Day of Week` | String | Engineered day name (`Monday` to `Sunday`) |
| `City` | String | Engineered city and state label (for example, `Austin, TX`) |
| `Sales` | Float | Engineered line-item revenue (`Quantity Ordered * Price Each`) |
| `Order Value Tier` | String | Engineered NumPy classification (`High Value` if `Sales >= $100`, else `Standard`) |

### How Messy Data Was Handled

To mirror real-world exports, the raw CSVs include blank rows, partial missing values, repeated header rows embedded mid-file, exact duplicate rows, and non-numeric strings (`"two"`, `"N/A"`, `"invalid"`, `"error"`, `"free"`) inside numeric columns.

| Cleaning Step | Rows Remaining | Rows Removed |
| :--- | :---: | :---: |
| Raw combined dataset | 20,199 | — |
| Drop rows with missing (`NaN`) values | 19,868 | 331 |
| Remove repeated header rows (`Order Date`, `Order ID`) | 19,836 | 32 |
| Remove exact duplicate rows | 19,686 | 150 |
| Coerce numeric/datetime types and drop invalid rows | 19,629 | 57 |
| **Total Cleaned Dataset** | **19,629** | **570 (2.82%)** |

## Folder Structure

```text
sales-data-analysis/
├── data/
│   ├── raw/
│   │   ├── sales_2025_01_january.csv
│   │   ├── ...
│   │   └── sales_2025_12_december.csv
│   └── processed/
│       └── sales_cleaned.csv
├── notebooks/
│   └── sales_analysis.ipynb
├── outputs/
│   ├── charts/
│   │   ├── monthly_sales.png
│   │   ├── peak_hours.png
│   │   ├── price_vs_quantity.png
│   │   ├── sales_by_city.png
│   │   ├── top_product_pairs.png
│   │   ├── top_products_quantity.png
│   │   └── top_products_revenue.png
│   └── tables/
│       ├── business_insights.txt
│       ├── hourly_orders.csv
│       ├── monthly_sales.csv
│       ├── product_performance.csv
│       ├── sales_by_city.csv
│       ├── summary_metrics.csv
│       └── top_product_pairs.csv
├── src/
│   ├── analysis.py
│   └── generate_data.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Methodology

1. **Import and Combine:** Read all 12 monthly CSV files from `data/raw/` as strings to avoid premature type errors and concatenate them into a single DataFrame.
2. **Data Cleaning:** Drop rows containing `NaN` values, filter out repeated header rows, remove exact duplicates, convert `Quantity Ordered` and `Price Each` with `pd.to_numeric(..., errors="coerce")`, parse `Order Date` with `pd.to_datetime`, drop any coerced `NaN` rows, reset the index, and export `data/processed/sales_cleaned.csv`.
3. **Feature Engineering:** Extract `Month`, `Month Name`, `Hour`, `Day of Week`, and `City` (`City, ST`). Compute `Sales` via NumPy array multiplication and assign `Order Value Tier` with `np.where`.
4. **NumPy Summary Aggregations:** Calculate total revenue (`$2,260,280.01`), total units (`26,899`), total unique orders (`16,952`), average order value (`$133.33`), mean line-item sale (`$115.15`), median line-item sale (`$69.98`), 90th-percentile line-item sale (`$249.99`), and high-value item share (`39.14%`).
5. **Exploratory & Visual Analysis:** Aggregate monthly sales, city sales, product volume and revenue, price-vs-quantity relationships, hourly order traffic, and co-occurring product pairs within shared `Order ID` values, saving all tables to `outputs/tables/` and all charts at 180 DPI to `outputs/charts/`.

## Results

### Key Metrics Summary

| Metric | Value |
| :--- | :--- |
| **Total Annual Revenue** | `$2,260,280.01` |
| **Unique Orders** | `16,952` |
| **Total Units Sold** | `26,899` |
| **Average Order Value (AOV)** | `$133.33` |
| **Best Month** | `Dec` (`$360,440.69`) |
| **Worst Month** | `Jan` (`$120,116.00`) |
| **Top City** | `Austin, TX` (`$331,098.09`, `2,503` orders) |
| **Top Product (Revenue)** | `27-Inch 4K Monitor` (`$531,226.02`) |
| **Top Product (Quantity)** | `Braided USB-C Cable` (`4,807` units) |
| **Peak Order Hour** | `12:00` (`1,366` orders) |
| **Top Product Pair** | `Braided USB-C Cable + Fast Wireless Charger` (`705` orders) |

### 1. Monthly Sales Revenue

![Monthly Sales Revenue](outputs/charts/monthly_sales.png)

Revenue climbs steadily from Q1 into Q3 and surges sharply in Q4. **December** is the strongest month at **`$360,440.69`** (2,607 orders), while **January** is the lowest at **`$120,116.00`** (934 orders). Together, **November (`$283,439.45`) and December (`$360,440.69`)** account for **`$643,880.14`** (**28.5%** of annual revenue).

### 2. Sales by City

![Sales by City](outputs/charts/sales_by_city.png)

**Austin, TX** leads all nine markets with **`$331,098.09`** (**14.6%** of total revenue across 2,503 orders), followed closely by **Seattle, WA** (**`$323,565.99`**, 2,472 orders) and **Chicago, IL** (**`$274,503.25`**, 2,103 orders). **Minneapolis, MN** recorded the lowest volume at **`$162,199.53`**.

### 3. Top-Selling Products by Quantity Ordered

![Top Products by Quantity](outputs/charts/top_products_quantity.png)

Lower-priced accessories dominate unit volume: **Braided USB-C Cable** leads with **4,807 units**, followed by **Fast Wireless Charger** (**4,418 units**) and **Ergonomic Wireless Mouse** (**3,276 units**).

### 4. Top-Selling Products by Revenue

![Top Products by Revenue](outputs/charts/top_products_revenue.png)

High-ticket hardware drives top-line revenue. **27-Inch 4K Monitor** ranks first at **`$531,226.02`** (1,398 units), followed by **Wireless Noise-Canceling Headphones** at **`$456,231.75`** (1,825 units) and **Mechanical Keyboard** at **`$290,917.62`** (2,238 units).

### 5. Product Price vs. Quantity Relationship

![Price vs Quantity](outputs/charts/price_vs_quantity.png)

There is a clear inverse relationship between unit price and unit volume: items priced under `$60` account for the highest unit counts, whereas big-ticket items like the `$379.99` monitor sell fewer units but contribute the largest share of revenue.

### 6. Peak Order Hours

![Peak Order Hours](outputs/charts/peak_hours.png)

Order volume follows a bimodal daily curve with a midday peak at **12:00** (**1,366 orders**) and a nearly equal evening peak at **19:00** (**1,349 orders**), with **11:00** (**1,304 orders**) ranking third. Traffic drops sharply after 21:00 and remains minimal between 00:00 and 05:00.

### 7. Products Frequently Bought Together

![Top Product Pairs](outputs/charts/top_product_pairs.png)

Four natural accessory and workstation bundles dominate multi-item orders:
1. **Braided USB-C Cable + Fast Wireless Charger** — 705 orders
2. **Ergonomic Wireless Mouse + Mechanical Keyboard** — 693 orders
3. **27-Inch 4K Monitor + USB-C Multiport Hub** — 539 orders
4. **Portable Bluetooth Speaker + Wireless Noise-Canceling Headphones** — 448 orders

## Key Business Insights and Recommendations

1. **Front-Load Q4 Inventory and Promotions:** With 28.5% of annual revenue concentrated in November and December, stock levels for top revenue drivers (`27-Inch 4K Monitor`, `Wireless Noise-Canceling Headphones`) should be scaled up by October.
2. **Schedule Ads Around 11:00 and 18:00:** Launching paid social and search campaigns 30–60 minutes before the 12:00 and 19:00 peaks captures customers right as purchase intent rises.
3. **Bundle Complementary Products at Checkout:** Offering a 5–10% bundle discount on `Braided USB-C Cable + Fast Wireless Charger`, `Mechanical Keyboard + Ergonomic Wireless Mouse`, and `27-Inch 4K Monitor + USB-C Multiport Hub` directly targets the most common multi-item baskets and lifts average order value (`$133.33`).
4. **Prioritize High-Performing Tech Hubs:** Austin, Seattle, and Chicago generate over 41% of total revenue; regional ad spend and faster fulfillment options should prioritize these markets while testing targeted promotions in lower-volume cities like Miami and Minneapolis.

## How to Run

### Locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/generate_data.py
python src/analysis.py
```

On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.

### In Google Colab

1. Upload the project folder (or clone your GitHub repository) into your Colab workspace.
2. Open `notebooks/sales_analysis.ipynb` in Google Colab.
3. If `data/raw/` is not already present, run `!python src/generate_data.py` in a cell first.
4. Run **Runtime -> Run all** to execute every cleaning, analysis, and visualization cell end-to-end.

## Challenges Faced and How They Were Solved

- **Mixed Data Types in CSV Ingestion:** Repeated header rows and non-numeric strings (`"N/A"`, `"two"`) caused Pandas to infer `object` types for numeric columns. Loading all columns as `str`, stripping repeated headers first, and applying `pd.to_numeric(..., errors="coerce")` followed by `dropna()` resolved the type conflicts cleanly.
- **Extracting Clean City Labels:** Parsing `Purchase Address` required splitting on commas and separating the state code from the ZIP code so `Austin, TX 78701` aggregated cleanly as `Austin, TX`.
- **Counting Product Pairs Without Double-Counting:** Grouping by `Order ID`, deduplicating products within an order, and sorting before calling `itertools.combinations(..., 2)` ensured `A + B` and `B + A` were never counted as separate pairs.

## Future Improvements

- Add profit margin data per SKU to compare gross profit alongside top-line revenue.
- Segment weekday versus weekend purchasing behavior across cities.
- Build an interactive dashboard (for example with Plotly or Streamlit) for filtering by category, city, and date range.

## Learning Outcomes

- Practiced end-to-end data wrangling on messy multi-file CSV exports using Pandas and NumPy.
- Strengthened skills in designing clean, readable Matplotlib charts including dual-axis plots and annotated time-series curves.
- Learned how to structure a reproducible analytics project with both a modular CLI script (`src/analysis.py`) and a documented Jupyter notebook (`notebooks/sales_analysis.ipynb`).

## Author

- **Name:** Adyasa Anusaya Samal
- **GitHub:** https://github.com/samaladyasa/sales_data_analysis
- **LinkedIn:** https://lnkd.in/p/gJhEGpCa
