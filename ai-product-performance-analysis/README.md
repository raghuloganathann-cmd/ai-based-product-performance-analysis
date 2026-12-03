# AI-Based Product Performance Analysis

A simple base project that uses machine learning to judge how well each product is performing.

## What it does
1. **Sentiment AI** - TF-IDF + Logistic Regression is trained on customer reviews and scores each review.
2. **Sales forecast** - Linear Regression predicts the next 3 months of unit sales per product.
3. **Performance score** - Revenue (30%), forecast growth (25%), sentiment (20%), rating (15%), return rate (10%).
4. **Segmentation** - K-Means groups products into Top performer / Average / Needs attention.

## Run
```
pip install -r requirements.txt
python main.py
```
Sample data is created automatically (`generate_data.py`). Results appear in `output/`:
`product_report.csv`, `score_ranking.png`, `sentiment_vs_growth.png`, `sales_forecast.png`.

## Use your own data
Replace the two files in `data/` and keep the columns:
- `sales.csv`: product_id, product, category, month (YYYY-MM), units, revenue, returns
- `reviews.csv`: product_id, review, rating (1-5)

## Files
- `main.py` - analysis pipeline
- `generate_data.py` - sample data generator
- `requirements.txt` - dependencies
