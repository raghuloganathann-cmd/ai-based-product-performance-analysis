"""AI-Based Product Performance Analysis

Pipeline
1. Sentiment AI   - TF-IDF + Logistic Regression learns from review text/ratings.
2. Forecast AI    - Linear Regression forecasts the next months of unit sales.
3. Scoring        - Combines revenue, growth, sentiment, rating and returns.
4. Segmentation   - K-Means groups products into performance tiers.
Outputs go to the output/ folder (CSV report + charts).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

FORECAST_MONTHS = 3
os.makedirs("output", exist_ok=True)


def load_data():
    sales = pd.read_csv("data/sales.csv")
    reviews = pd.read_csv("data/reviews.csv")
    return sales, reviews


def sentiment_analysis(reviews):
    """Train a text classifier (rating >= 4 positive, <= 2 negative) and score every review."""
    labelled = reviews[reviews["rating"] != 3]
    X_train, X_test, y_train, y_test = train_test_split(
        labelled["review"], (labelled["rating"] >= 4).astype(int),
        test_size=0.25, random_state=1, stratify=(labelled["rating"] >= 4))
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=500))
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Sentiment model accuracy: {acc:.1%}")
    reviews = reviews.copy()
    reviews["sentiment"] = model.predict_proba(reviews["review"])[:, 1]  # 0 = negative, 1 = positive
    return reviews


def forecast_sales(sales):
    """Fit a linear trend per product; return forecasts and growth vs. the last 3 months."""
    rows, forecasts = [], {}
    for pid, g in sales.groupby("product_id"):
        g = g.sort_values("month")
        x = np.arange(len(g)).reshape(-1, 1)
        model = LinearRegression().fit(x, g["units"])
        future = np.arange(len(g), len(g) + FORECAST_MONTHS).reshape(-1, 1)
        pred = model.predict(future)
        forecasts[pid] = pred
        recent = g["units"].tail(3).mean()
        rows.append((pid, (pred.mean() - recent) / recent * 100))
    return pd.DataFrame(rows, columns=["product_id", "forecast_growth_pct"]), forecasts


def build_report(sales, reviews):
    reviews = sentiment_analysis(reviews)
    growth, forecasts = forecast_sales(sales)

    s = sales.groupby(["product_id", "product", "category"]).agg(
        revenue=("revenue", "sum"), units=("units", "sum"), returns=("returns", "sum")).reset_index()
    s["return_rate_pct"] = s["returns"] / s["units"] * 100
    r = reviews.groupby("product_id").agg(avg_rating=("rating", "mean"),
                                          sentiment=("sentiment", "mean")).reset_index()
    df = s.merge(r, on="product_id").merge(growth, on="product_id")

    def norm(col):
        return (df[col] - df[col].min()) / (df[col].max() - df[col].min())

    df["score"] = (100 * (0.30 * norm("revenue") + 0.25 * norm("forecast_growth_pct")
                          + 0.20 * norm("sentiment") + 0.15 * norm("avg_rating")
                          + 0.10 * (1 - norm("return_rate_pct")))).round(1)

    # K-Means segmentation on the same signals; tiers are named by average score
    feats = pd.DataFrame({c: norm(c) for c in ["revenue", "forecast_growth_pct", "sentiment", "avg_rating"]})
    feats["returns"] = 1 - norm("return_rate_pct")
    df["cluster"] = KMeans(n_clusters=3, n_init=10, random_state=1).fit_predict(feats)
    order = df.groupby("cluster")["score"].mean().sort_values(ascending=False).index
    names = dict(zip(order, ["Top performer", "Average", "Needs attention"]))
    df["tier"] = df["cluster"].map(names)
    df = df.drop(columns="cluster").sort_values("score", ascending=False).round(2)
    return df, forecasts


def make_charts(df, sales, forecasts):
    colors = {"Top performer": "#0e6e6e", "Average": "#b8962e", "Needs attention": "#e0623f"}

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df["product"], df["score"], color=df["tier"].map(colors))
    ax.invert_yaxis(); ax.set_xlabel("Performance score (0-100)")
    ax.set_title("Product performance score")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()], labels=colors.keys())
    fig.tight_layout(); fig.savefig("output/score_ranking.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for _, row in df.iterrows():
        ax.scatter(row["sentiment"] * 100, row["forecast_growth_pct"], s=row["revenue"] / 3000,
                   color=colors[row["tier"]], alpha=.8)
        ax.annotate(row["product"], (row["sentiment"] * 100, row["forecast_growth_pct"]), fontsize=8,
                    xytext=(6, 4), textcoords="offset points")
    ax.axhline(0, color="grey", lw=.8)
    ax.set_xlabel("Customer sentiment (% positive)"); ax.set_ylabel("Forecast sales growth (%)")
    ax.set_title("Sentiment vs. growth (bubble size = revenue)")
    fig.tight_layout(); fig.savefig("output/sentiment_vs_growth.png", dpi=130); plt.close(fig)

    top, low = df.iloc[0], df.iloc[-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    for ax, row in zip(axes, [top, low]):
        g = sales[sales["product_id"] == row["product_id"]].sort_values("month")
        n = len(g)
        ax.plot(range(n), g["units"], color="#3b5b92", label="Actual")
        ax.plot(range(n, n + FORECAST_MONTHS), forecasts[row["product_id"]], "--o", color="#e0623f", label="Forecast")
        ax.set_title(f"{row['product']} ({row['tier']})"); ax.set_xlabel("Month index"); ax.set_ylabel("Units")
        ax.legend()
    fig.tight_layout(); fig.savefig("output/sales_forecast.png", dpi=130); plt.close(fig)


def main():
    if not os.path.exists("data/sales.csv"):
        import generate_data  # noqa: F401  (creates sample data)
    sales, reviews = load_data()
    df, forecasts = build_report(sales, reviews)
    df.to_csv("output/product_report.csv", index=False)
    make_charts(df, sales, forecasts)
    print("\n=== Product performance report ===")
    print(df[["product", "revenue", "forecast_growth_pct", "sentiment", "avg_rating",
              "return_rate_pct", "score", "tier"]].to_string(index=False))
    print("\nSaved: output/product_report.csv and 3 charts in output/")


if __name__ == "__main__":
    main()
