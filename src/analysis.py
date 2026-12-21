from collections import Counter
from itertools import combinations
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


PRIMARY_COLOR = "#2B5B84"
ACCENT_COLOR = "#E07A5F"
SECONDARY_COLOR = "#3D405B"
HIGHLIGHT_COLOR = "#81B29A"
MUTED_COLOR = "#8D99AE"

MONTH_LABELS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def configure_plot_style():
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["axes.edgecolor"] = "#CCCCCC"
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 11


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.3, color="#999999")
    ax.set_axisbelow(True)


def load_raw_data(raw_dir):
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    frames = [pd.read_csv(path, dtype=str) for path in csv_files]
    combined_df = pd.concat(frames, ignore_index=True)
    return combined_df, len(csv_files)


def clean_sales_data(raw_df):
    raw_count = len(raw_df)

    df = raw_df.dropna().copy()
    after_dropna = len(df)

    df = df[df["Order Date"] != "Order Date"].copy()
    df = df[df["Order ID"] != "Order ID"].copy()
    after_headers = len(df)

    df = df.drop_duplicates().copy()
    after_dedup = len(df)

    df["Quantity Ordered"] = pd.to_numeric(df["Quantity Ordered"], errors="coerce")
    df["Price Each"] = pd.to_numeric(df["Price Each"], errors="coerce")
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df = df.dropna(subset=["Quantity Ordered", "Price Each", "Order Date"]).copy()

    df["Quantity Ordered"] = df["Quantity Ordered"].astype(int)
    df["Price Each"] = df["Price Each"].astype(float)
    df = df.reset_index(drop=True)
    cleaned_count = len(df)

    stats = {
        "raw_rows": raw_count,
        "after_dropna": after_dropna,
        "after_header_removal": after_headers,
        "after_dedup": after_dedup,
        "cleaned_rows": cleaned_count,
        "removed_rows": raw_count - cleaned_count,
    }
    return df, stats


def extract_city_state(address):
    parts = [part.strip() for part in str(address).split(",")]
    if len(parts) < 3:
        return "Unknown"
    city = parts[1]
    state = parts[2].split()[0]
    return f"{city}, {state}"


def engineer_features(df):
    enriched = df.copy()
    enriched["Month"] = enriched["Order Date"].dt.month
    enriched["Month Name"] = enriched["Order Date"].dt.strftime("%b")
    enriched["Hour"] = enriched["Order Date"].dt.hour
    enriched["Day of Week"] = enriched["Order Date"].dt.day_name()
    enriched["City"] = enriched["Purchase Address"].apply(extract_city_state)
    enriched["Sales"] = np.round(
        enriched["Quantity Ordered"].to_numpy() * enriched["Price Each"].to_numpy(),
        2,
    )
    enriched["Order Value Tier"] = np.where(
        enriched["Sales"].to_numpy() >= 100.0,
        "High Value",
        "Standard",
    )
    return enriched


def compute_monthly_sales(df):
    monthly = (
        df.groupby(["Month", "Month Name"], as_index=False)
        .agg(
            Total_Sales=("Sales", "sum"),
            Total_Orders=("Order ID", "nunique"),
            Units_Sold=("Quantity Ordered", "sum"),
        )
        .sort_values("Month")
        .reset_index(drop=True)
    )
    monthly["Total_Sales"] = monthly["Total_Sales"].round(2)
    return monthly


def compute_city_sales(df):
    city_sales = (
        df.groupby("City", as_index=False)
        .agg(
            Total_Sales=("Sales", "sum"),
            Total_Orders=("Order ID", "nunique"),
            Units_Sold=("Quantity Ordered", "sum"),
        )
        .sort_values("Total_Sales", ascending=False)
        .reset_index(drop=True)
    )
    city_sales["Total_Sales"] = city_sales["Total_Sales"].round(2)
    return city_sales


def compute_product_performance(df):
    products = (
        df.groupby(["Product", "Category"], as_index=False)
        .agg(
            Quantity_Ordered=("Quantity Ordered", "sum"),
            Total_Revenue=("Sales", "sum"),
            Avg_Price=("Price Each", "mean"),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    products["Total_Revenue"] = products["Total_Revenue"].round(2)
    products["Avg_Price"] = products["Avg_Price"].round(2)
    return products


def compute_hourly_orders(df):
    hourly = (
        df.groupby("Hour", as_index=False)
        .agg(
            Total_Orders=("Order ID", "nunique"),
            Total_Sales=("Sales", "sum"),
        )
        .sort_values("Hour")
        .reset_index(drop=True)
    )
    hourly["Total_Sales"] = hourly["Total_Sales"].round(2)
    return hourly


def compute_top_product_pairs(df, top_n=10):
    multi_item_orders = df[df.duplicated(subset=["Order ID"], keep=False)].copy()
    grouped = multi_item_orders.groupby("Order ID")["Product"].apply(list)

    pair_counter = Counter()
    for product_list in grouped:
        unique_sorted = sorted(set(product_list))
        if len(unique_sorted) >= 2:
            pair_counter.update(combinations(unique_sorted, 2))

    top_pairs = pair_counter.most_common(top_n)
    pairs_df = pd.DataFrame(
        [
            {
                "Product_1": pair[0],
                "Product_2": pair[1],
                "Pair_Label": f"{pair[0]} + {pair[1]}",
                "Co_Occurrence_Count": count,
            }
            for pair, count in top_pairs
        ]
    )
    return pairs_df


def compute_numpy_metrics(df):
    sales_arr = df["Sales"].to_numpy()
    qty_arr = df["Quantity Ordered"].to_numpy()
    order_totals = df.groupby("Order ID")["Sales"].sum().to_numpy()

    return {
        "total_revenue": float(np.sum(sales_arr)),
        "total_units": int(np.sum(qty_arr)),
        "total_orders": int(df["Order ID"].nunique()),
        "avg_line_item_sale": float(np.mean(sales_arr)),
        "median_line_item_sale": float(np.median(sales_arr)),
        "p90_line_item_sale": float(np.percentile(sales_arr, 90)),
        "avg_order_value": float(np.mean(order_totals)),
        "high_value_share_pct": float(
            np.mean(df["Order Value Tier"].to_numpy() == "High Value") * 100.0
        ),
    }


def plot_monthly_sales(monthly_df, output_path):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [
        ACCENT_COLOR if m in (11, 12) else PRIMARY_COLOR
        for m in monthly_df["Month"]
    ]
    bars = ax.bar(monthly_df["Month Name"], monthly_df["Total_Sales"], color=colors, width=0.65)
    ax.set_title("Monthly Sales Revenue (2025)", pad=14)
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Sales (USD)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    style_axes(ax, grid_axis="y")

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 3500,
            f"${height / 1000:.0f}k",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=SECONDARY_COLOR,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_city_sales(city_df, output_path):
    ordered = city_df.sort_values("Total_Sales", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [
        ACCENT_COLOR if i == len(ordered) - 1 else PRIMARY_COLOR
        for i in range(len(ordered))
    ]
    bars = ax.barh(ordered["City"], ordered["Total_Sales"], color=colors, height=0.65)
    ax.set_title("Total Sales Revenue by City", pad=14)
    ax.set_xlabel("Total Sales (USD)")
    ax.set_ylabel("City")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    style_axes(ax, grid_axis="x")

    max_val = ordered["Total_Sales"].max()
    ax.set_xlim(0, max_val * 1.15)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"${width:,.0f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color=SECONDARY_COLOR,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_top_products_quantity(product_df, output_path):
    ordered = product_df.sort_values("Quantity_Ordered", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(ordered["Product"], ordered["Quantity_Ordered"], color=PRIMARY_COLOR, height=0.65)
    ax.set_title("Top-Selling Products by Quantity Ordered", pad=14)
    ax.set_xlabel("Total Units Sold")
    ax.set_ylabel("Product")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    style_axes(ax, grid_axis="x")

    max_val = ordered["Quantity_Ordered"].max()
    ax.set_xlim(0, max_val * 1.12)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,}",
            va="center",
            ha="left",
            fontsize=8.5,
            color=SECONDARY_COLOR,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_top_products_revenue(product_df, output_path):
    ordered = product_df.sort_values("Total_Revenue", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(ordered["Product"], ordered["Total_Revenue"], color=HIGHLIGHT_COLOR, height=0.65)
    ax.set_title("Top-Selling Products by Total Revenue", pad=14)
    ax.set_xlabel("Total Revenue (USD)")
    ax.set_ylabel("Product")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    style_axes(ax, grid_axis="x")

    max_val = ordered["Total_Revenue"].max()
    ax.set_xlim(0, max_val * 1.15)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"${width:,.0f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color=SECONDARY_COLOR,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_price_vs_quantity(product_df, output_path):
    ordered = product_df.sort_values("Quantity_Ordered", ascending=False).reset_index(drop=True)
    x_pos = np.arange(len(ordered))

    fig, ax1 = plt.subplots(figsize=(11.5, 6))
    ax1.bar(x_pos, ordered["Quantity_Ordered"], color=PRIMARY_COLOR, alpha=0.85, width=0.6, label="Quantity Ordered")
    ax1.set_xlabel("Product")
    ax1.set_ylabel("Quantity Ordered (Units)", color=PRIMARY_COLOR)
    ax1.tick_params(axis="y", labelcolor=PRIMARY_COLOR)
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ordered["Product"], rotation=38, ha="right", fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.25, color="#999999")
    ax1.set_axisbelow(True)

    ax2 = ax1.twinx()
    ax2.plot(
        x_pos,
        ordered["Avg_Price"],
        color=ACCENT_COLOR,
        marker="o",
        linewidth=2.2,
        markersize=6,
        label="Unit Price ($)",
    )
    ax2.set_ylabel("Unit Price (USD)", color=ACCENT_COLOR)
    ax2.tick_params(axis="y", labelcolor=ACCENT_COLOR)
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax2.spines["top"].set_visible(False)

    ax1.set_title("Product Quantity Ordered vs. Unit Price", pad=14)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_peak_hours(hourly_df, output_path):
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.plot(
        hourly_df["Hour"],
        hourly_df["Total_Orders"],
        color=PRIMARY_COLOR,
        marker="o",
        linewidth=2.4,
        markersize=6,
    )
    ax.fill_between(hourly_df["Hour"], hourly_df["Total_Orders"], color=PRIMARY_COLOR, alpha=0.12)

    peak_idx = hourly_df["Total_Orders"].idxmax()
    peak_hour = int(hourly_df.loc[peak_idx, "Hour"])
    peak_orders = int(hourly_df.loc[peak_idx, "Total_Orders"])
    ax.scatter([peak_hour], [peak_orders], color=ACCENT_COLOR, s=90, zorder=5)
    ax.annotate(
        f"Peak: {peak_hour:02d}:00 ({peak_orders:,} orders)",
        xy=(peak_hour, peak_orders),
        xytext=(peak_hour + 1.2, peak_orders + 40),
        arrowprops={"arrowstyle": "->", "color": ACCENT_COLOR, "lw": 1.2},
        fontsize=9.5,
        fontweight="bold",
        color=SECONDARY_COLOR,
    )

    ax.set_title("Order Volume by Hour of Day", pad=14)
    ax.set_xlabel("Hour of Day (24-Hour Clock)")
    ax.set_ylabel("Number of Orders")
    ax.set_xticks(range(0, 24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    style_axes(ax, grid_axis="both")

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_top_product_pairs(pairs_df, output_path):
    ordered = pairs_df.sort_values("Co_Occurrence_Count", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    bars = ax.barh(ordered["Pair_Label"], ordered["Co_Occurrence_Count"], color=SECONDARY_COLOR, height=0.65)
    ax.set_title("Top 10 Product Pairs Frequently Bought Together", pad=14)
    ax.set_xlabel("Orders Containing Both Products")
    ax.set_ylabel("Product Pair")
    style_axes(ax, grid_axis="x")

    max_val = ordered["Co_Occurrence_Count"].max()
    ax.set_xlim(0, max_val * 1.15)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,}",
            va="center",
            ha="left",
            fontsize=8.5,
            color=SECONDARY_COLOR,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def generate_business_insights(monthly_df, city_df, product_df, hourly_df, pairs_df, metrics):
    best_month_row = monthly_df.loc[monthly_df["Total_Sales"].idxmax()]
    worst_month_row = monthly_df.loc[monthly_df["Total_Sales"].idxmin()]
    nov_dec_sales = float(
        monthly_df[monthly_df["Month"].isin([11, 12])]["Total_Sales"].sum()
    )
    nov_dec_share = (nov_dec_sales / metrics["total_revenue"]) * 100.0

    best_city_row = city_df.iloc[0]
    best_city_share = (float(best_city_row["Total_Sales"]) / metrics["total_revenue"]) * 100.0

    top_qty_row = product_df.sort_values("Quantity_Ordered", ascending=False).iloc[0]
    top_rev_row = product_df.sort_values("Total_Revenue", ascending=False).iloc[0]

    top_hours = hourly_df.sort_values("Total_Orders", ascending=False).head(3)
    peak_hour_list = [f"{int(h):02d}:00" for h in top_hours["Hour"]]
    peak_hour_single = int(top_hours.iloc[0]["Hour"])
    peak_hour_orders = int(top_hours.iloc[0]["Total_Orders"])

    top_pair = pairs_df.iloc[0]

    insights = [
        (
            f"Total revenue reached ${metrics['total_revenue']:,.2f} across "
            f"{metrics['total_orders']:,} unique orders and {metrics['total_units']:,} units sold "
            f"(average order value: ${metrics['avg_order_value']:,.2f})."
        ),
        (
            f"Strong Q4 seasonality: {best_month_row['Month Name']} was the best month at "
            f"${best_month_row['Total_Sales']:,.2f}, while {worst_month_row['Month Name']} was the lowest at "
            f"${worst_month_row['Total_Sales']:,.2f}. November and December together brought in "
            f"${nov_dec_sales:,.2f} ({nov_dec_share:.1f}% of annual revenue)."
        ),
        (
            f"{best_city_row['City']} led all markets with ${best_city_row['Total_Sales']:,.2f} "
            f"in sales ({best_city_share:.1f}% of total revenue) across {int(best_city_row['Total_Orders']):,} orders."
        ),
        (
            f"{top_rev_row['Product']} delivered the highest revenue at "
            f"${top_rev_row['Total_Revenue']:,.2f} ({int(top_rev_row['Quantity_Ordered']):,} units), "
            f"while {top_qty_row['Product']} led unit volume with {int(top_qty_row['Quantity_Ordered']):,} units sold."
        ),
        (
            f"Order activity peaked at {peak_hour_single:02d}:00 ({peak_hour_orders:,} orders), "
            f"with top traffic hours at {', '.join(peak_hour_list)}. Scheduling ad campaigns "
            f"just before 11:00 and 18:00 targets both daily peaks."
        ),
        (
            f"The most frequent product bundle was '{top_pair['Pair_Label']}' "
            f"({int(top_pair['Co_Occurrence_Count']):,} co-occurrences), indicating a strong cross-sell opportunity."
        ),
    ]
    return insights


def run_pipeline():
    configure_plot_style()

    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    charts_dir = project_root / "outputs" / "charts"
    tables_dir = project_root / "outputs" / "tables"

    processed_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    raw_df, file_count = load_raw_data(raw_dir)
    print(f"Loaded {file_count} monthly CSV files: {len(raw_df):,} raw rows")

    cleaned_df, clean_stats = clean_sales_data(raw_df)
    print(
        f"Cleaning summary: raw={clean_stats['raw_rows']:,}, "
        f"after_dropna={clean_stats['after_dropna']:,}, "
        f"after_header_removal={clean_stats['after_header_removal']:,}, "
        f"after_dedup={clean_stats['after_dedup']:,}, "
        f"final_cleaned={clean_stats['cleaned_rows']:,} "
        f"(removed {clean_stats['removed_rows']:,} rows)"
    )

    featured_df = engineer_features(cleaned_df)
    cleaned_csv_path = processed_dir / "sales_cleaned.csv"
    featured_df.to_csv(cleaned_csv_path, index=False)
    print(f"Saved cleaned dataset to {cleaned_csv_path}")

    monthly_df = compute_monthly_sales(featured_df)
    city_df = compute_city_sales(featured_df)
    product_df = compute_product_performance(featured_df)
    hourly_df = compute_hourly_orders(featured_df)
    pairs_df = compute_top_product_pairs(featured_df, top_n=10)
    metrics = compute_numpy_metrics(featured_df)

    monthly_df.to_csv(tables_dir / "monthly_sales.csv", index=False)
    city_df.to_csv(tables_dir / "sales_by_city.csv", index=False)
    product_df.to_csv(tables_dir / "product_performance.csv", index=False)
    hourly_df.to_csv(tables_dir / "hourly_orders.csv", index=False)
    pairs_df.to_csv(tables_dir / "top_product_pairs.csv", index=False)

    metrics_df = pd.DataFrame(
        [{"Metric": k, "Value": round(v, 2) if isinstance(v, float) else v} for k, v in metrics.items()]
    )
    metrics_df.to_csv(tables_dir / "summary_metrics.csv", index=False)

    plot_monthly_sales(monthly_df, charts_dir / "monthly_sales.png")
    plot_city_sales(city_df, charts_dir / "sales_by_city.png")
    plot_top_products_quantity(product_df, charts_dir / "top_products_quantity.png")
    plot_top_products_revenue(product_df, charts_dir / "top_products_revenue.png")
    plot_price_vs_quantity(product_df, charts_dir / "price_vs_quantity.png")
    plot_peak_hours(hourly_df, charts_dir / "peak_hours.png")
    plot_top_product_pairs(pairs_df, charts_dir / "top_product_pairs.png")

    insights = generate_business_insights(
        monthly_df, city_df, product_df, hourly_df, pairs_df, metrics
    )
    insights_path = tables_dir / "business_insights.txt"
    insights_path.write_text("\n".join(f"- {line}" for line in insights) + "\n", encoding="utf-8")

    print("\nKey Business Insights:")
    for item in insights:
        print(f"  * {item}")


if __name__ == "__main__":
    run_pipeline()
