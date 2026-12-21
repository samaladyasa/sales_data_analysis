from pathlib import Path
import random
import numpy as np
import pandas as pd


PRODUCT_CATALOG = {
    "Wireless Noise-Canceling Headphones": ("Audio", 249.99, 0.08),
    "Portable Bluetooth Speaker": ("Audio", 89.99, 0.09),
    "Studio USB Microphone": ("Audio", 119.99, 0.05),
    "Mechanical Keyboard": ("Computing", 129.99, 0.09),
    "Ergonomic Wireless Mouse": ("Computing", 59.99, 0.12),
    "27-Inch 4K Monitor": ("Computing", 379.99, 0.05),
    "USB-C Multiport Hub": ("Computing", 44.99, 0.10),
    "Fast Wireless Charger": ("Accessories", 34.99, 0.13),
    "Braided USB-C Cable": ("Accessories", 16.99, 0.15),
    "Laptop Cooling Stand": ("Accessories", 39.99, 0.06),
    "Smart LED Desk Lamp": ("Smart Home", 54.99, 0.04),
    "Wi-Fi Smart Plug Pack": ("Smart Home", 29.99, 0.04),
}

CITY_WEIGHTS = {
    ("Austin", "TX", "78701"): 0.15,
    ("Seattle", "WA", "98101"): 0.14,
    ("Chicago", "IL", "60601"): 0.13,
    ("Boston", "MA", "02108"): 0.12,
    ("Denver", "CO", "80202"): 0.11,
    ("Atlanta", "GA", "30301"): 0.10,
    ("San Diego", "CA", "92101"): 0.10,
    ("Miami", "FL", "33101"): 0.08,
    ("Minneapolis", "MN", "55401"): 0.07,
}

STREET_NAMES = [
    "Maple Ave",
    "Oak St",
    "Cedar Ln",
    "Pine Rd",
    "Washington Blvd",
    "Lakeview Dr",
    "Parkway Ave",
    "Sunset Blvd",
    "Highland St",
    "River Rd",
    "Main St",
    "Elm St",
]

MONTHLY_ORDER_COUNTS = {
    1: 950,
    2: 900,
    3: 1150,
    4: 1220,
    5: 1350,
    6: 1300,
    7: 1250,
    8: 1320,
    9: 1450,
    10: 1550,
    11: 2150,
    12: 2650,
}

HOUR_WEIGHTS = [
    0.008, 0.005, 0.004, 0.003, 0.004, 0.008,
    0.015, 0.025, 0.040, 0.055, 0.072, 0.082,
    0.085, 0.076, 0.068, 0.062, 0.060, 0.065,
    0.078, 0.084, 0.072, 0.052, 0.032, 0.015,
]

PRODUCT_BUNDLES = [
    ("Mechanical Keyboard", "Ergonomic Wireless Mouse", 0.30),
    ("27-Inch 4K Monitor", "USB-C Multiport Hub", 0.24),
    ("Fast Wireless Charger", "Braided USB-C Cable", 0.28),
    ("Wireless Noise-Canceling Headphones", "Portable Bluetooth Speaker", 0.18),
]


def build_address(rng):
    cities = list(CITY_WEIGHTS.keys())
    weights = list(CITY_WEIGHTS.values())
    city, state, zip_code = rng.choices(cities, weights=weights, k=1)[0]
    street_num = rng.randint(100, 999)
    street = rng.choice(STREET_NAMES)
    return f"{street_num} {street}, {city}, {state} {zip_code}"


def build_order_timestamp(month, year, rng):
    days_in_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]
    day = rng.randint(1, days_in_month)
    hour = rng.choices(range(24), weights=HOUR_WEIGHTS, k=1)[0]
    minute = rng.randint(0, 59)
    return f"{year}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:00"


def pick_quantity(price, rng):
    if price < 40:
        return rng.choices([1, 2, 3, 4], weights=[0.58, 0.25, 0.12, 0.05])[0]
    if price < 100:
        return rng.choices([1, 2, 3], weights=[0.74, 0.20, 0.06])[0]
    return rng.choices([1, 2], weights=[0.90, 0.10])[0]


def generate_month_rows(month, year, start_order_id, rng):
    products = list(PRODUCT_CATALOG.keys())
    product_weights = [PRODUCT_CATALOG[p][2] for p in products]
    rows = []
    order_id = start_order_id
    num_orders = MONTHLY_ORDER_COUNTS[month]

    for _ in range(num_orders):
        order_date = build_order_timestamp(month, year, rng)
        address = build_address(rng)

        if rng.random() < 0.14:
            bundle_names = [(a, b) for a, b, _ in PRODUCT_BUNDLES]
            bundle_weights = [w for _, _, w in PRODUCT_BUNDLES]
            first_prod, second_prod = rng.choices(bundle_names, weights=bundle_weights, k=1)[0]
            items = [first_prod, second_prod]
            if rng.random() < 0.15:
                extra_prod = rng.choices(products, weights=product_weights, k=1)[0]
                if extra_prod not in items:
                    items.append(extra_prod)
        else:
            items = [rng.choices(products, weights=product_weights, k=1)[0]]

        for item in items:
            category, price, _ = PRODUCT_CATALOG[item]
            qty = pick_quantity(price, rng)
            rows.append({
                "Order ID": str(order_id),
                "Product": item,
                "Category": category,
                "Quantity Ordered": str(qty),
                "Price Each": f"{price:.2f}",
                "Order Date": order_date,
                "Purchase Address": address,
            })

        order_id += 1

    return rows, order_id


def inject_messiness(df, rng):
    records = df.to_dict("records")
    total = len(records)

    for idx in rng.sample(range(total), max(5, int(total * 0.012))):
        col = rng.choice(["Product", "Quantity Ordered", "Price Each", "Purchase Address", "Order Date"])
        records[idx][col] = np.nan

    for idx in rng.sample(range(total), max(2, int(total * 0.004))):
        records[idx] = {col: np.nan for col in df.columns}

    for idx in rng.sample(range(total), max(3, int(total * 0.004))):
        if rng.random() < 0.5:
            records[idx]["Quantity Ordered"] = rng.choice(["two", "N/A", "invalid"])
        else:
            records[idx]["Price Each"] = rng.choice(["N/A", "error", "free"])

    dup_indices = rng.sample(range(total), max(4, int(total * 0.008)))
    for idx in dup_indices:
        records.append(dict(records[idx]))

    header_row = {col: col for col in df.columns}
    for _ in range(rng.randint(2, 4)):
        insert_pos = rng.randint(0, len(records))
        records.insert(insert_pos, dict(header_row))

    return pd.DataFrame(records)


def main():
    rng = random.Random(42)
    np.random.seed(42)

    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    month_names = [
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    ]

    year = 2025
    next_order_id = 100001
    total_rows = 0

    for month_num, month_name in enumerate(month_names, start=1):
        rows, next_order_id = generate_month_rows(month_num, year, next_order_id, rng)
        month_df = pd.DataFrame(rows)
        messy_df = inject_messiness(month_df, rng)

        file_path = raw_dir / f"sales_{year}_{month_num:02d}_{month_name}.csv"
        messy_df.to_csv(file_path, index=False)
        total_rows += len(messy_df)
        print(f"Created {file_path.name}: {len(messy_df)} rows")

    print(f"Total raw rows created across 12 files: {total_rows}")


if __name__ == "__main__":
    main()
