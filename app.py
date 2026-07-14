import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Sentiment Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOTLY_TEMPLATE = "plotly_white"

# --------------------------------------------------------------------------------
# DATA LOADING
# --------------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(r"Customer_Sentiment.csv")
    # Standardize text columns
    for col in ["gender", "age_group", "region", "product_category",
                "purchase_channel", "platform", "sentiment",
                "issue_resolved", "complaint_registered"]:
        df[col] = df[col].astype(str).str.strip()

    # Simplify age groups into the 4 buckets requested (46-60 & 60+ -> 46+)
    age_map = {
        "18-25": "18-25",
        "26-35": "26-35",
        "36-45": "36-45",
        "46-60": "46+",
        "60+": "46+",
    }
    df["age_group_simple"] = df["age_group"].map(age_map).fillna(df["age_group"])
    return df

df = load_data()

AGE_ORDER = ["18-25", "26-35", "36-45", "46+"]
SENTIMENT_ORDER = ["positive", "neutral", "negative"]
SENTIMENT_COLORS = {"positive": "#2e55cc", "neutral": "#e4cbae", "negative": "#5df178"}

# --------------------------------------------------------------------------------
# SIDEBAR — NAVIGATION
# --------------------------------------------------------------------------------
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "🔎 Dataset Overview",
        "😊 Sentiment Analysis",
        "⭐ Rating Analysis",
        "📦 Product Analysis",
        "🌍 Region Analysis",
        "🚻 Gender Analysis",
        "🎂 Age Group Analysis",
        "📮 Complaint Analysis",
        "⏱️ Response Time Analysis",
        "🔗 Correlation Analysis",
        "✅ Conclusion",
    ],
)

st.sidebar.markdown("---")
st.sidebar.title("🎛️ Interactive Filters")
st.sidebar.caption("Filters apply to every page in this dashboard.")

selected_products = st.sidebar.multiselect(
    "Product Category", sorted(df["product_category"].unique()),
    default=sorted(df["product_category"].unique())
)
selected_regions = st.sidebar.multiselect(
    "Region", sorted(df["region"].unique()),
    default=sorted(df["region"].unique())
)
selected_gender = st.sidebar.multiselect(
    "Gender", sorted(df["gender"].unique()),
    default=sorted(df["gender"].unique())
)
selected_sentiment = st.sidebar.multiselect(
    "Sentiment", SENTIMENT_ORDER,
    default=SENTIMENT_ORDER
)
selected_channel = st.sidebar.multiselect(
    "Purchase Channel", sorted(df["purchase_channel"].unique()),
    default=sorted(df["purchase_channel"].unique())
)
rating_range = st.sidebar.slider(
    "Customer Rating Range", 1, 5, (1, 5)
)

if st.sidebar.button("🔄 Reset Filters"):
    st.rerun()

# --------------------------------------------------------------------------------
# APPLY FILTERS
# --------------------------------------------------------------------------------
fdf = df[
    (df["product_category"].isin(selected_products)) &
    (df["region"].isin(selected_regions)) &
    (df["gender"].isin(selected_gender)) &
    (df["sentiment"].isin(selected_sentiment)) &
    (df["purchase_channel"].isin(selected_channel)) &
    (df["customer_rating"].between(rating_range[0], rating_range[1]))
]

st.sidebar.markdown("---")
st.sidebar.metric("Rows after filtering", f"{len(fdf):,} / {len(df):,}")

if fdf.empty:
    st.warning("⚠️ No data matches the selected filters. Please broaden your filter selection in the sidebar.")
    st.stop()

# --------------------------------------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------------------------------------
def kpi_card(col, label, value, help_text=None):
    col.metric(label, value, help=help_text)


def section_title(title, emoji=""):
    st.markdown(f"## {emoji} {title}")
    st.markdown("---")


def style_fig(fig, title=None, height=400):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=title,
        height=height,
        margin=dict(l=20, r=20, t=50, b=20),
        legend_title_text="",
    )
    return fig


def plot(fig, key=None):
    st.plotly_chart(fig, use_container_width=True, key=key)


# ================================================================================
# 1. HOME PAGE
# ================================================================================
if page == "🏠 Home":
    st.title("📊 Customer Sentiment Analysis Dashboard")
    st.caption("An interactive EDA dashboard built with Python, Plotly & Streamlit")
    st.markdown("")

    total_customers = fdf["customer_id"].nunique()
    avg_rating = fdf["customer_rating"].mean()
    total_products = fdf["product_category"].nunique()
    pos_pct = (fdf["sentiment"] == "positive").mean() * 100
    neg_pct = (fdf["sentiment"] == "negative").mean() * 100
    total_complaints = (fdf["complaint_registered"] == "yes").sum()

    r1 = st.columns(3)
    kpi_card(r1[0], "👥 Total Customers", f"{total_customers:,}")
    kpi_card(r1[1], "⭐ Average Rating", f"{avg_rating:.2f} / 5")
    kpi_card(r1[2], "📦 Total Product Categories", f"{total_products}")

    r2 = st.columns(3)
    kpi_card(r2[0], "😊 Positive Reviews", f"{pos_pct:.1f}%")
    kpi_card(r2[1], "😟 Negative Reviews", f"{neg_pct:.1f}%")
    kpi_card(r2[2], "📮 Total Complaints", f"{total_complaints:,}")

    st.markdown("")
    st.info(
        "Use the **sidebar** to filter the data by product, region, gender, sentiment, "
        "purchase channel, and rating — every page updates instantly. Charts are fully "
        "interactive: hover for details, click legend items to isolate categories, and "
        "drag to zoom."
    )

    c1, c2 = st.columns(2)
    with c1:
        counts = fdf["sentiment"].value_counts().reindex(SENTIMENT_ORDER).fillna(0).reset_index()
        counts.columns = ["sentiment", "count"]
        fig = px.bar(counts, x="sentiment", y="count", color="sentiment",
                     color_discrete_map=SENTIMENT_COLORS, text="count")
        fig.update_traces(textposition="outside")
        style_fig(fig, "Sentiment Snapshot")
        plot(fig, "home_sentiment")
    with c2:
        region_counts = fdf["region"].value_counts().reset_index()
        region_counts.columns = ["region", "count"]
        fig = px.bar(region_counts, x="count", y="region", orientation="h",
                     color="count", color_continuous_scale="Blues", text="count")
        fig.update_layout(yaxis=dict(categoryorder="total ascending"))
        style_fig(fig, "Customers by Region")
        plot(fig, "home_region")

# ================================================================================
# 2. DATASET OVERVIEW
# ================================================================================
elif page == "🔎 Dataset Overview":
    section_title("Dataset Overview", "🔎")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{fdf.shape[0]:,}")
    c2.metric("Columns", f"{fdf.shape[1]}")
    c3.metric("Missing Values", f"{fdf.isnull().sum().sum()}")

    st.subheader("Column Names & Data Types")
    dtype_df = pd.DataFrame({
        "Column": fdf.columns,
        "Data Type": fdf.dtypes.astype(str).values,
        "Missing Values": fdf.isnull().sum().values,
    })
    st.dataframe(dtype_df, use_container_width=True)

    st.subheader("Statistical Summary (Numerical Columns)")
    st.dataframe(fdf.describe(), use_container_width=True)

    st.subheader("First 5 Rows")
    st.dataframe(fdf.head(), use_container_width=True)

    st.subheader("Last 5 Rows")
    st.dataframe(fdf.tail(), use_container_width=True)

# ================================================================================
# 3. SENTIMENT ANALYSIS
# ================================================================================
elif page == "😊 Sentiment Analysis":
    section_title("Sentiment Analysis", "😊")

    counts = fdf["sentiment"].value_counts().reindex(SENTIMENT_ORDER).fillna(0)
    pos_pct = counts.get("positive", 0) / counts.sum() * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("😊 Positive", f"{int(counts.get('positive',0)):,}")
    c2.metric("😐 Neutral", f"{int(counts.get('neutral',0)):,}")
    c3.metric("😟 Negative", f"{int(counts.get('negative',0)):,}")

    st.markdown(f"**{pos_pct:.1f}%** of customers in the current filter selection are satisfied (positive sentiment).")

    c1, c2 = st.columns(2)
    with c1:
        cdf = counts.reset_index()
        cdf.columns = ["sentiment", "count"]
        fig = px.bar(cdf, x="sentiment", y="count", color="sentiment",
                     color_discrete_map=SENTIMENT_COLORS, text="count")
        fig.update_traces(textposition="outside")
        style_fig(fig, "Sentiment Count")
        plot(fig, "sent_count")
    with c2:
        cdf = counts.reset_index()
        cdf.columns = ["sentiment", "count"]
        fig = px.pie(cdf, names="sentiment", values="count", hole=0.4,
                     color="sentiment", color_discrete_map=SENTIMENT_COLORS)
        fig.update_traces(textinfo="label+percent")
        style_fig(fig, "Sentiment Share")
        plot(fig, "sent_pie")

# ================================================================================
# 4. RATING ANALYSIS
# ================================================================================
elif page == "⭐ Rating Analysis":
    section_title("Rating Analysis", "⭐")

    c1, c2, c3 = st.columns(3)
    c1.metric("Average Rating", f"{fdf['customer_rating'].mean():.2f}")
    c2.metric("Most Common Rating", f"{fdf['customer_rating'].mode()[0]}")
    c3.metric("Median Rating", f"{fdf['customer_rating'].median():.0f}")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(fdf, x="customer_rating", nbins=5, color_discrete_sequence=["#3498db"])
        fig.update_layout(bargap=0.15, xaxis=dict(dtick=1))
        style_fig(fig, "Rating Distribution")
        plot(fig, "rating_hist")
    with c2:
        fig = px.box(fdf, y="customer_rating", points="outliers", color_discrete_sequence=["#9b59b6"])
        style_fig(fig, "Rating Spread (Box Plot)")
        plot(fig, "rating_box")

# ================================================================================
# 5. PRODUCT ANALYSIS
# ================================================================================
elif page == "📦 Product Analysis":
    section_title("Product Analysis", "📦")

    avg_rating_by_product = fdf.groupby("product_category")["customer_rating"].mean().sort_values(ascending=False)
    complaints_by_product = fdf[fdf["complaint_registered"] == "yes"]["product_category"].value_counts()
    negative_by_product = fdf[fdf["sentiment"] == "negative"]["product_category"].value_counts()
    review_counts_by_product = fdf["product_category"].value_counts()

    c1, c2, c3 = st.columns(3)
    c1.metric("🏆 Highest Rated Product", avg_rating_by_product.index[0] if len(avg_rating_by_product) else "N/A")
    c2.metric("⚠️ Most Complaints", complaints_by_product.index[0] if len(complaints_by_product) else "N/A")
    c3.metric("😟 Most Negative Reviews", negative_by_product.index[0] if len(negative_by_product) else "N/A")

    c1, c2 = st.columns(2)
    with c1:
        rdf = avg_rating_by_product.reset_index()
        rdf.columns = ["product_category", "avg_rating"]
        fig = px.bar(rdf, x="avg_rating", y="product_category", orientation="h",
                     color="avg_rating", color_continuous_scale="Viridis")
        fig.update_layout(yaxis=dict(categoryorder="total ascending"))
        style_fig(fig, "Average Rating by Product", height=450)
        plot(fig, "prod_avg_rating")
    with c2:
        cdf = review_counts_by_product.reset_index()
        cdf.columns = ["product_category", "count"]
        fig = px.bar(cdf, x="count", y="product_category", orientation="h",
                     color="count", color_continuous_scale="Magma")
        fig.update_layout(yaxis=dict(categoryorder="total ascending"))
        style_fig(fig, "Number of Reviews by Product", height=450)
        plot(fig, "prod_review_count")

    st.subheader("Complaints by Product")
    cdf = complaints_by_product.reset_index()
    cdf.columns = ["product_category", "complaints"]
    fig = px.bar(cdf, x="product_category", y="complaints", color_discrete_sequence=["#2d4784"])
    style_fig(fig, None, height=380)
    plot(fig, "prod_complaints")

# ================================================================================
# 6. REGION ANALYSIS
# ================================================================================
elif page == "🌍 Region Analysis":
    section_title("Region Analysis", "🌍")

    avg_rating_by_region = fdf.groupby("region")["customer_rating"].mean().sort_values(ascending=False)
    complaints_by_region = fdf[fdf["complaint_registered"] == "yes"]["region"].value_counts()

    c1, c2 = st.columns(2)
    c1.metric("😊 Happiest Region", avg_rating_by_region.index[0])
    c2.metric("⚠️ Most Complaints Region", complaints_by_region.index[0] if len(complaints_by_region) else "N/A")

    c1, c2 = st.columns(2)
    with c1:
        rdf = avg_rating_by_region.reset_index()
        rdf.columns = ["region", "avg_rating"]
        fig = px.bar(rdf, x="region", y="avg_rating", color="avg_rating",
                     color_continuous_scale="Teal")
        style_fig(fig, "Average Rating by Region")
        plot(fig, "region_avg_rating")
    with c2:
        cdf = fdf["region"].value_counts().reset_index()
        cdf.columns = ["region", "count"]
        fig = px.bar(cdf, x="region", y="count", color="count",
                     color_continuous_scale="Sunset")
        style_fig(fig, "Customer Count by Region")
        plot(fig, "region_count")

# ================================================================================
# 7. GENDER ANALYSIS
# ================================================================================
elif page == "🚻 Gender Analysis":
    section_title("Gender Analysis", "🚻")

    c1, c2 = st.columns(2)
    with c1:
        cdf = fdf["gender"].value_counts().reset_index()
        cdf.columns = ["gender", "count"]
        fig = px.bar(cdf, x="gender", y="count", color="gender",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        style_fig(fig, "Customer Count by Gender")
        plot(fig, "gender_count")
    with c2:
        rdf = fdf.groupby("gender")["customer_rating"].mean().reset_index()
        fig = px.bar(rdf, x="gender", y="customer_rating", color="gender",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        style_fig(fig, "Average Rating by Gender")
        plot(fig, "gender_avg_rating")

    st.subheader("Sentiment by Gender")
    sdf = fdf.groupby(["gender", "sentiment"]).size().reset_index(name="count")
    fig = px.bar(sdf, x="gender", y="count", color="sentiment", barmode="group",
                 category_orders={"sentiment": SENTIMENT_ORDER},
                 color_discrete_map=SENTIMENT_COLORS)
    style_fig(fig, None, height=420)
    plot(fig, "gender_sentiment")

# ================================================================================
# 8. AGE GROUP ANALYSIS
# ================================================================================
elif page == "🎂 Age Group Analysis":
    section_title("Age Group Analysis", "🎂")
    st.caption("Age groups: 18–25, 26–35, 36–45, 46+ (original 46-60 and 60+ combined)")

    avg_rating_by_age = fdf.groupby("age_group_simple")["customer_rating"].mean().reindex(AGE_ORDER)
    complaints_by_age = fdf[fdf["complaint_registered"] == "yes"]["age_group_simple"].value_counts().reindex(AGE_ORDER).fillna(0)

    c1, c2 = st.columns(2)
    c1.metric("🏆 Best-Rating Age Group", avg_rating_by_age.idxmax())
    c2.metric("⚠️ Most Complaints Age Group", complaints_by_age.idxmax())

    c1, c2 = st.columns(2)
    with c1:
        cdf = fdf["age_group_simple"].value_counts().reindex(AGE_ORDER).fillna(0).reset_index()
        cdf.columns = ["age_group", "count"]
        fig = px.bar(cdf, x="age_group", y="count", color="age_group",
                     category_orders={"age_group": AGE_ORDER},
                     color_discrete_sequence=px.colors.qualitative.Set2)
        style_fig(fig, "Customer Count by Age Group")
        plot(fig, "age_count")
    with c2:
        fig = px.box(fdf, x="age_group_simple", y="customer_rating", color="age_group_simple",
                     category_orders={"age_group_simple": AGE_ORDER},
                     color_discrete_sequence=px.colors.qualitative.Set2)
        style_fig(fig, "Rating Distribution by Age Group")
        fig.update_layout(showlegend=False)
        plot(fig, "age_box")

# ================================================================================
# 9. COMPLAINT ANALYSIS
# ================================================================================
elif page == "📮 Complaint Analysis":
    section_title("Complaint Analysis", "📮")

    complaint_counts = fdf["complaint_registered"].value_counts()
    resolved_counts = fdf[fdf["complaint_registered"] == "yes"]["issue_resolved"].value_counts()

    c1, c2 = st.columns(2)
    c1.metric("Complaints Registered", f"{complaint_counts.get('yes', 0):,}")
    c2.metric("No Complaints", f"{complaint_counts.get('no', 0):,}")

    c1, c2 = st.columns(2)
    with c1:
        cdf = complaint_counts.reset_index()
        cdf.columns = ["complaint_registered", "count"]
        fig = px.pie(cdf, names="complaint_registered", values="count", hole=0.4,
                     color="complaint_registered",
                     color_discrete_map={"yes": "#7e3ce7", "no": "#ff964f"})
        fig.update_traces(textinfo="label+percent")
        style_fig(fig, "Complaint Registered vs Not")
        plot(fig, "complaint_pie")
    with c2:
        if len(resolved_counts) > 0:
            rdf = resolved_counts.reset_index()
            rdf.columns = ["issue_resolved", "count"]
            fig = px.bar(rdf, x="issue_resolved", y="count", color="issue_resolved",
                         color_discrete_map={"yes": "#2e78cc", "no": "#e74c3c"})
            style_fig(fig, "Resolved vs Unresolved (of Complaints)")
            plot(fig, "resolved_bar")
        else:
            st.info("No complaints in the current filter selection.")

# ================================================================================
# 10. RESPONSE TIME ANALYSIS
# ================================================================================
elif page == "⏱️ Response Time Analysis":
    section_title("Response Time Analysis", "⏱️")

    c1, c2 = st.columns(2)
    c1.metric("Average Response Time", f"{fdf['response_time_hours'].mean():.1f} hrs")
    c2.metric("Median Response Time", f"{fdf['response_time_hours'].median():.1f} hrs")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(fdf, x="response_time_hours", nbins=20, color_discrete_sequence=["#e67e22"])
        fig.update_layout(bargap=0.05)
        style_fig(fig, "Response Time Distribution")
        plot(fig, "resp_hist")
    with c2:
        fig = px.box(fdf, y="response_time_hours", points="outliers", color_discrete_sequence=["#f39c12"])
        style_fig(fig, "Response Time Spread")
        plot(fig, "resp_box")

# ================================================================================
# 11. CORRELATION ANALYSIS
# ================================================================================
elif page == "🔗 Correlation Analysis":
    section_title("Correlation Analysis", "🔗")

    num_df = fdf[["customer_rating", "response_time_hours"]].copy()
    corr = num_df.corr()

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(data=go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.columns,
            colorscale="RdBu", zmin=-1, zmax=1,
            text=np.round(corr.values, 2), texttemplate="%{text}",
        ))
        style_fig(fig, "Correlation Heatmap")
        plot(fig, "corr_heatmap")
    with c2:
        fig = px.scatter(fdf, x="response_time_hours", y="customer_rating",
                         color="sentiment", color_discrete_map=SENTIMENT_COLORS,
                         opacity=0.5, category_orders={"sentiment": SENTIMENT_ORDER})
        style_fig(fig, "Rating vs Response Time")
        plot(fig, "corr_scatter")

    r_value = corr.loc["customer_rating", "response_time_hours"]
    direction = "negative" if r_value < 0 else "positive"
    st.info(f"📌 Correlation between response time and rating: **{r_value:.2f}** ({direction} relationship).")

# ================================================================================
# 12. CONCLUSION
# ================================================================================
elif page == "✅ Conclusion":
    section_title("Conclusion & Key Findings", "✅")

    pos_pct = (fdf["sentiment"] == "positive").mean() * 100
    neg_pct = (fdf["sentiment"] == "negative").mean() * 100
    best_product = fdf.groupby("product_category")["customer_rating"].mean().idxmax()
    best_region = fdf.groupby("region")["customer_rating"].mean().idxmax()
    corr_val = fdf[["customer_rating", "response_time_hours"]].corr().iloc[0, 1]
    resolution_rate = (fdf[fdf["complaint_registered"] == "yes"]["issue_resolved"] == "yes").mean() * 100 \
        if (fdf["complaint_registered"] == "yes").sum() > 0 else np.nan

    st.markdown(f"""
- **Sentiment:** Positive reviews make up **{pos_pct:.1f}%** of the filtered data vs **{neg_pct:.1f}%** negative.
- **Top Product:** **{best_product}** has the highest average customer rating.
- **Top Region:** **{best_region}** shows the highest average satisfaction.
- **Response Time vs Rating:** The correlation is **{corr_val:.2f}**, suggesting that
  {"longer response times are associated with lower ratings." if corr_val < 0 else "response time has little to no negative effect on ratings."}
- **Complaint Resolution Rate:** {"{:.1f}%".format(resolution_rate) if not np.isnan(resolution_rate) else "N/A"} of
  registered complaints were marked as resolved.
    """)

    st.success("This concludes the Exploratory Data Analysis of the Customer Sentiment dataset. "
               "Adjust the sidebar filters to explore specific segments in more depth.")
