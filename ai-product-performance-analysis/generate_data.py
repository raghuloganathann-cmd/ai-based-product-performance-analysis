"""Creates sample data: data/sales.csv and data/reviews.csv.
Replace these two files with your real data (keep the same columns)."""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
os.makedirs("data", exist_ok=True)

# product_id, name, category, price, base monthly units, monthly trend, quality (0-1)
PRODUCTS = [
    (1, "SmartWatch X", "Wearables", 199, 400, 14, 0.85),
    (2, "NoiseCancel Pro", "Audio", 149, 520, 6, 0.80),
    (3, "EcoBottle", "Home", 25, 900, -4, 0.60),
    (4, "PowerBank 20K", "Accessories", 39, 700, 2, 0.70),
    (5, "Gaming Mouse G7", "Accessories", 59, 350, 9, 0.75),
    (6, "Smart Lamp", "Home", 45, 300, -9, 0.35),
    (7, "Fitness Band Lite", "Wearables", 49, 650, -12, 0.30),
    (8, "BT Speaker Mini", "Audio", 35, 480, 0, 0.55),
]
months = pd.period_range("2025-01", "2026-11", freq="M")

sales = []
for pid, name, cat, price, base, trend, q in PRODUCTS:
    for i, m in enumerate(months):
        units = max(20, int(base + trend * i + rng.normal(0, base * 0.06)
                            + 0.08 * base * np.sin(i / 12 * 2 * np.pi)))
        returns = int(units * np.clip(rng.normal(0.14 - 0.12 * q, 0.01), 0.01, 0.4))
        sales.append((pid, name, cat, str(m), units, units * price, returns))
pd.DataFrame(sales, columns=["product_id", "product", "category", "month",
                             "units", "revenue", "returns"]).to_csv("data/sales.csv", index=False)

GOOD = ["Excellent quality, works perfectly", "Love it, great value for money",
        "Very happy with this purchase", "Fantastic battery life and design",
        "Highly recommend, exceeded expectations", "Smooth, reliable and easy to use"]
OK = ["It is okay, does the job", "Average quality for the price",
      "Decent but nothing special", "Works fine, shipping was slow"]
BAD = ["Terrible, stopped working after a week", "Poor quality, waste of money",
       "Very disappointed, broke quickly", "Battery drains fast, would not buy again",
       "Cheap build and bad support", "Does not work as described"]

reviews = []
for pid, name, cat, price, base, trend, q in PRODUCTS:
    for _ in range(80):
        r = rng.random()
        if r < q * 0.9:
            text, rating = rng.choice(GOOD), int(rng.choice([4, 5, 5]))
        elif r < 0.9:
            text, rating = rng.choice(OK), 3
        else:
            text, rating = rng.choice(BAD), int(rng.choice([1, 2]))
        if r >= q * 0.9 and r >= 0.5 + q * 0.4:
            text, rating = rng.choice(BAD), int(rng.choice([1, 2]))
        reviews.append((pid, text, rating))
pd.DataFrame(reviews, columns=["product_id", "review", "rating"]).to_csv("data/reviews.csv", index=False)
print("Sample data written to data/sales.csv and data/reviews.csv")
