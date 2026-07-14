# Customer Sentiment Analysis Dashboard

An interactive EDA (Exploratory Data Analysis) dashboard built with **Python, Pandas, Plotly, and Streamlit** — no machine learning involved. Great for a B.Tech mini project.

## Files
- `app.py` — the full dashboard (single file, multi-page via sidebar navigation)
- `Customer_Sentiment.csv` — the dataset (25,000 rows, 13 columns)
- `requirements.txt` — Python dependencies

## How to run

1. Install Python 3.9+ if you don't already have it.
2. Open a terminal in this folder and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the dashboard:
   ```bash
   streamlit run app.py
   ```
4. Your browser will open automatically at `http://localhost:8501`.

> Make sure `Customer_Sentiment.csv` stays in the **same folder** as `app.py` — the app loads it with a relative path.

## Features

- **12 analysis sections** navigable from the sidebar: Home, Dataset Overview, Sentiment, Rating, Product, Region, Gender, Age Group, Complaint, Response Time, Correlation, and Conclusion.
- **Global interactive filters** in the sidebar (product, region, gender, sentiment, purchase channel, rating range) — every page updates live based on your selection.
- **Fully interactive Plotly charts** — hover for exact values/tooltips, click legend entries to isolate a category, drag to zoom, pan, and export any chart as a PNG straight from its toolbar. Includes bar charts, pie charts, histograms, box plots, a scatter plot, and a correlation heatmap.
- Cached data loading (`@st.cache_data`) for fast reloading.

## Notes on the dataset
The dataset's `age_group` column already comes pre-binned as `18-25, 26-35, 36-45, 46-60, 60+`. The dashboard merges `46-60` and `60+` into a single `46+` group (stored as `age_group_simple`) to match the requested 4 age buckets, while keeping the original column intact for reference.

## Deploying (optional)
To share it as a live link, push this folder to a GitHub repo and deploy for free on [Streamlit Community Cloud](https://streamlit.io/cloud) — just point it at `app.py`.
