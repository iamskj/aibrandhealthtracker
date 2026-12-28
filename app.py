
import streamlit as st
import pandas as pd
import plotly.express as px


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Brand Health Tracker",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Brand Health Tracker")
st.caption(
    "Analyse customer sentiment, identify complaints, "
    "and compare brand performance."
)


# ==================================================
# 2. LOAD DATASET
# ==================================================

@st.cache_data
def load_data():
    data = pd.read_csv("data/processed/cleaned_reviews.csv")

    required_columns = [
        "Brand",
        "Product",
        "Sentiment",
        "SentimentScore",
        "ReviewTitle",
        "ReviewBody",
        "ComplaintCategory"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}"
        )

    return data


try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ==================================================
# 3. HELPER FUNCTION
# ==================================================

def count_complaints(reviews):

    complaints = reviews["ComplaintCategory"].dropna()

    complaints = complaints.astype(str).str.split(r"[,;|]")

    complaints = complaints.explode().str.strip()

    complaints = complaints[
        (complaints != "") &
        (complaints.str.lower() != "nan")
    ]

    return complaints.value_counts()


def calculate_complaint_percentage(reviews):

    negative_reviews = reviews[
        reviews["Sentiment"] == "negative"
    ]

    if negative_reviews.empty:
        return pd.Series(dtype=float)

    complaint_counts = count_complaints(negative_reviews)

    return (
        complaint_counts / len(negative_reviews)
    ) * 100


# ==================================================
# 4. OVERALL PROJECT STATISTICS
# ==================================================

st.divider()
st.header("📌 Overall Project Overview")

total_reviews = len(df)

positive_reviews = (
    df["Sentiment"] == "positive"
).sum()

negative_reviews = (
    df["Sentiment"] == "negative"
).sum()

neutral_reviews = (
    df["Sentiment"] == "neutral"
).sum()

positive_percentage = (
    positive_reviews / total_reviews * 100
    if total_reviews else 0
)

negative_percentage = (
    negative_reviews / total_reviews * 100
    if total_reviews else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Reviews", f"{total_reviews:,}")
col2.metric("Positive Reviews", f"{positive_percentage:.2f}%")
col3.metric("Negative Reviews", f"{negative_percentage:.2f}%")
col4.metric("Brands Analysed", df["Brand"].nunique())


# ==================================================
# 5. BRAND AND PRODUCT FILTERS
# ==================================================

st.divider()
st.header("🔍 Explore Brand Performance")

filter_col1, filter_col2 = st.columns(2)

with filter_col1:

    brand_options = [
        "All Brands"
    ] + sorted(df["Brand"].dropna().unique().tolist())

    selected_brand = st.selectbox(
        "Select a Brand",
        brand_options
    )

with filter_col2:

    if selected_brand == "All Brands":
        brand_data = df.copy()
    else:
        brand_data = df[
            df["Brand"] == selected_brand
        ].copy()

    product_options = [
        "All Products"
    ] + sorted(
        brand_data["Product"].dropna().unique().tolist()
    )

    selected_product = st.selectbox(
        "Select a Product",
        product_options
    )


filtered_df = brand_data.copy()

if selected_product != "All Products":
    filtered_df = filtered_df[
        filtered_df["Product"] == selected_product
    ]


if filtered_df.empty:
    st.warning("No reviews found for this selection.")
    st.stop()


# ==================================================
# 6. FILTERED BRAND/PRODUCT KPIs
# ==================================================

st.subheader("Selected Dataset Performance")

filtered_total = len(filtered_df)

filtered_positive = (
    filtered_df["Sentiment"] == "positive"
).sum()

filtered_negative = (
    filtered_df["Sentiment"] == "negative"
).sum()

filtered_neutral = (
    filtered_df["Sentiment"] == "neutral"
).sum()

filtered_avg_score = filtered_df[
    "SentimentScore"
].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Reviews", f"{filtered_total:,}")

col2.metric(
    "Positive",
    f"{filtered_positive:,}",
    f"{filtered_positive / filtered_total * 100:.2f}%"
)

col3.metric(
    "Negative",
    f"{filtered_negative:,}",
    f"{filtered_negative / filtered_total * 100:.2f}%"
)

col4.metric(
    "Average Sentiment Score",
    f"{filtered_avg_score:.3f}"
)


# ==================================================
# 7. SENTIMENT DISTRIBUTION
# ==================================================

st.divider()
st.header("📈 Sentiment Analysis")

sentiment_counts = (
    filtered_df.groupby(["Brand", "Sentiment"])
    .size()
    .reset_index(name="Review Count")
)

fig_sentiment = px.bar(
    sentiment_counts,
    x="Brand",
    y="Review Count",
    color="Sentiment",
    barmode="group",
    title="Sentiment Distribution by Brand",
    color_discrete_map={
        "positive": "#2ECC71",
        "negative": "#E74C3C",
        "neutral": "#95A5A6"
    }
)

st.plotly_chart(
    fig_sentiment,
    use_container_width=True
)


# ==================================================
# 8. COMPLAINT ANALYSIS
# ==================================================

st.divider()
st.header("⚠️ Customer Complaint Analysis")

negative_df = filtered_df[
    filtered_df["Sentiment"] == "negative"
]

if not negative_df.empty:

    complaint_counts = count_complaints(negative_df)

    if not complaint_counts.empty:

        complaint_df = complaint_counts.reset_index()

        complaint_df.columns = [
            "Complaint Category",
            "Review Count"
        ]

        fig_complaints = px.bar(
            complaint_df,
            x="Complaint Category",
            y="Review Count",
            title="Most Frequently Identified Complaints",
            color="Review Count",
            text="Review Count"
        )

        fig_complaints.update_layout(
            xaxis_title="Complaint Category",
            yaxis_title="Number of Reviews"
        )

        st.plotly_chart(
            fig_complaints,
            use_container_width=True
        )

        st.caption(
            "One review can match multiple complaint categories. "
            "These are keyword-based matches, not verified product defects."
        )

    else:
        st.info("No complaint categories available.")

else:
    st.info("No negative reviews found for this selection.")


# ==================================================
# 9. PRODUCT-WISE SENTIMENT COMPARISON
# ==================================================

st.divider()
st.header("🎧 Product-Wise Sentiment Comparison")

product_sentiment = (
    filtered_df.groupby(["Product", "Sentiment"])
    .size()
    .reset_index(name="Review Count")
)

fig_product = px.bar(
    product_sentiment,
    x="Product",
    y="Review Count",
    color="Sentiment",
    barmode="group",
    title="Sentiment Across Products",
    color_discrete_map={
        "positive": "#2ECC71",
        "negative": "#E74C3C",
        "neutral": "#95A5A6"
    }
)

st.plotly_chart(
    fig_product,
    use_container_width=True
)


# ==================================================
# 10. COMPETITOR COMPARISON
# ==================================================

st.divider()
st.header("🏆 Competitor Comparison")

# Use the complete dataset here.
# This comparison should not change when filters are selected.

brand_comparison = (
    df.groupby(["Brand", "Sentiment"])
    .size()
    .reset_index(name="Review Count")
)

brand_comparison["Percentage"] = (
    brand_comparison["Review Count"] /
    brand_comparison.groupby("Brand")[
        "Review Count"
    ].transform("sum")
) * 100

positive_comparison = brand_comparison[
    brand_comparison["Sentiment"] == "positive"
].copy()

positive_comparison = positive_comparison.sort_values(
    "Percentage",
    ascending=False
)

fig_comparison = px.bar(
    positive_comparison,
    x="Brand",
    y="Percentage",
    text="Percentage",
    title="Positive Sentiment Comparison Across Brands",
    color="Brand"
)

fig_comparison.update_traces(
    texttemplate="%{text:.2f}%",
    textposition="outside"
)

fig_comparison.update_layout(
    yaxis_title="Positive Sentiment (%)",
    xaxis_title="Brand",
    yaxis_range=[
        0,
        min(
            100,
            positive_comparison["Percentage"].max() + 15
        )
    ]
)

st.plotly_chart(
    fig_comparison,
    use_container_width=True
)

if not positive_comparison.empty:

    top_brand = positive_comparison.iloc[0]

    st.info(
        f"**{top_brand['Brand']}** currently leads the "
        f"comparison with {top_brand['Percentage']:.2f}% "
        "positive sentiment in this dataset."
    )


# ==================================================
# 11. SELECTED BRAND INSIGHTS
# ==================================================

st.divider()
st.header("💡 Selected Brand Insights")

selected_negative_percentage = (
    (filtered_df["Sentiment"] == "negative").mean() * 100
)

selected_positive_percentage = (
    (filtered_df["Sentiment"] == "positive").mean() * 100
)

st.write(f"**Selected Brand:** {selected_brand}")
st.write(f"**Selected Product:** {selected_product}")
st.write(
    f"**Positive Sentiment:** {selected_positive_percentage:.2f}%"
)
st.write(
    f"**Negative Sentiment:** {selected_negative_percentage:.2f}%"
)

if selected_negative_percentage > 30:

    st.warning(
        "A relatively high proportion of negative reviews "
        "was identified. The brand should investigate recurring "
        "customer complaints."
    )

else:

    st.success(
        "The selected dataset has less than 30% negative sentiment."
    )


# ==================================================
# 12. BOAT BRAND DEEP DIVE
# ==================================================

st.divider()
st.title("🔍 boAt Brand Deep Dive")

# This section deliberately uses the complete boAt dataset.
# It remains visible even when another brand is selected above.

boat_df = df[
    df["Brand"].str.lower() == "boat"
].copy()

if boat_df.empty:

    st.info(
        "No boAt reviews were found in the dataset."
    )

else:

    total_boat_reviews = len(boat_df)

    boat_positive = (
        boat_df["Sentiment"] == "positive"
    ).sum()

    boat_negative = (
        boat_df["Sentiment"] == "negative"
    ).sum()

    boat_neutral = (
        boat_df["Sentiment"] == "neutral"
    ).sum()

    boat_positive_percentage = (
        boat_positive / total_boat_reviews * 100
    )

    boat_negative_percentage = (
        boat_negative / total_boat_reviews * 100
    )

    boat_avg_score = boat_df[
        "SentimentScore"
    ].mean()

    st.subheader("boAt Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Reviews",
        f"{total_boat_reviews:,}"
    )

    col2.metric(
        "Positive Sentiment",
        f"{boat_positive_percentage:.2f}%"
    )

    col3.metric(
        "Negative Sentiment",
        f"{boat_negative_percentage:.2f}%"
    )

    col4.metric(
        "Average Sentiment Score",
        f"{boat_avg_score:.3f}"
    )

    # ----------------------------------------------
    # 13. BOAT SENTIMENT DISTRIBUTION
    # ----------------------------------------------

    st.subheader("boAt Sentiment Distribution")

    boat_sentiment = (
        boat_df["Sentiment"]
        .value_counts()
        .reset_index()
    )

    boat_sentiment.columns = [
        "Sentiment",
        "Review Count"
    ]

    fig_boat_sentiment = px.pie(
        boat_sentiment,
        names="Sentiment",
        values="Review Count",
        title="boAt Customer Sentiment",
        hole=0.4,
        color="Sentiment",
        color_discrete_map={
            "positive": "#2ECC71",
            "negative": "#E74C3C",
            "neutral": "#95A5A6"
        }
    )

    st.plotly_chart(
        fig_boat_sentiment,
        use_container_width=True
    )

    # ----------------------------------------------
    # 14. BOAT COMPLAINT ANALYSIS
    # ----------------------------------------------

    st.subheader("Most Common boAt Complaints")

    boat_negative_df = boat_df[
        boat_df["Sentiment"] == "negative"
    ]

    boat_complaints = count_complaints(
        boat_negative_df
    )

    if not boat_complaints.empty:

        boat_complaint_df = (
            boat_complaints.reset_index()
        )

        boat_complaint_df.columns = [
            "Complaint Category",
            "Review Count"
        ]

        boat_complaint_df["Percentage"] = (
            boat_complaint_df["Review Count"] /
            len(boat_negative_df)
        ) * 100

        fig_boat_complaints = px.bar(
            boat_complaint_df,
            x="Complaint Category",
            y="Percentage",
            text="Percentage",
            title="boAt Complaint Categories",
            color="Percentage"
        )

        fig_boat_complaints.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        st.plotly_chart(
            fig_boat_complaints,
            use_container_width=True
        )

        top_complaint = boat_complaint_df.sort_values(
            "Review Count",
            ascending=False
        ).iloc[0]

        st.write(
            f"**Most frequently identified complaint:** "
            f"{top_complaint['Complaint Category']}"
        )

        st.write(
            f"**Reviews matching this category:** "
            f"{top_complaint['Percentage']:.2f}% "
            "of negative reviews."
        )

    else:

        st.info(
            "No complaint categories found in boAt negative reviews."
        )

    # ----------------------------------------------
    # 15. BOAT PRODUCT-WISE PERFORMANCE
    # ----------------------------------------------

    st.subheader("boAt Product Performance")

    boat_product_sentiment = (
        boat_df.groupby(["Product", "Sentiment"])
        .size()
        .reset_index(name="Review Count")
    )

    fig_boat_products = px.bar(
        boat_product_sentiment,
        x="Product",
        y="Review Count",
        color="Sentiment",
        barmode="group",
        title="boAt Product-Wise Sentiment",
        color_discrete_map={
            "positive": "#2ECC71",
            "negative": "#E74C3C",
            "neutral": "#95A5A6"
        }
    )

    st.plotly_chart(
        fig_boat_products,
        use_container_width=True
    )

    # ----------------------------------------------
    # 16. BOAT BUSINESS INSIGHTS
    # ----------------------------------------------

    st.subheader("💡 boAt Business Insights")

    st.write(
        f"boAt has {boat_positive_percentage:.2f}% "
        "positive sentiment in the analysed reviews."
    )

    if not boat_complaints.empty:

        top_category = boat_complaints.index[0]

        st.write(
            f"The most frequently identified complaint category "
            f"is **{top_category}**."
        )

        recommendations = {
            "Battery and Durability": (
                "Investigate recurring battery and durability "
                "complaints. Focus on product reliability and "
                "long-term performance."
            ),
            "Sound Quality": (
                "Investigate sound-related feedback and prioritise "
                "consistent audio performance."
            ),
            "Connectivity": (
                "Review recurring connectivity feedback and "
                "investigate pairing and connection reliability."
            ),
            "Comfort and Fit": (
                "Study comfort-related feedback and consider "
                "improvements to fit and long-term usability."
            ),
            "Product Quality": (
                "Investigate recurring product quality feedback "
                "and improve quality assurance."
            ),
            "Value for Money": (
                "Review customer expectations around pricing, "
                "features and overall value."
            ),
            "Other": (
                "Review uncategorised complaints manually to "
                "identify additional improvement opportunities."
            )
        }

        recommendation = recommendations.get(
            top_category,
            "Review the most frequent customer complaints "
            "and investigate their underlying causes."
        )

        st.info(
            f"**Suggested Business Action:** {recommendation}"
        )

    else:

        st.info(
            "There are not enough categorised negative reviews "
            "to generate a complaint-based recommendation."
        )


# ==================================================
# 17. CUSTOMER REVIEW EXPLORER
# ==================================================

st.divider()
st.header("📝 Customer Review Explorer")

st.write(
    "Explore individual customer reviews using the "
    "brand, product and sentiment filters."
)

selected_sentiment = st.selectbox(
    "Filter by Sentiment",
    [
        "All Sentiments",
        "positive",
        "negative",
        "neutral"
    ]
)

# Start with the brand/product filtered dataset.
review_df = filtered_df.copy()

# Apply sentiment filter on top of it.
if selected_sentiment != "All Sentiments":

    review_df = review_df[
        review_df["Sentiment"] == selected_sentiment
    ]


review_limit = st.selectbox(
    "Number of Reviews to Display",
    [10, 25, 50, 100]
)

st.write(
    f"**Matching Reviews:** {len(review_df):,}"
)

display_columns = [
    "Brand",
    "Product",
    "ReviewTitle",
    "ReviewBody",
    "Sentiment"
]

st.dataframe(
    review_df[display_columns].head(review_limit),
    use_container_width=True,
    hide_index=True
)

# ----------------------------------------------
# DOWNLOAD FILTERED REVIEWS
# ----------------------------------------------

csv_data = review_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇️ Download Filtered Reviews",
    data=csv_data,
    file_name="filtered_customer_reviews.csv",
    mime="text/csv"
)


# ==================================================
# 18. FOOTER
# ==================================================

st.divider()

st.caption(
    "AI Brand Health Tracker | "
    "Sentiment analysis powered by VADER | "
    "Complaint categorisation based on keyword matching."
)

st.caption(
    "Note: Sentiment scores and complaint categories are "
    "automated estimates. They should not be interpreted "
    "as independently verified customer opinions or product defects."
)
