
# --------------------------------------------------
# 1. IMPORTING REQUIRED LIBRARIES
# --------------------------------------------------

import pandas as pd
import re
import os
import matplotlib.pyplot as plt

from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.util import ngrams

import nltk

nltk.download('stopwords')


# --------------------------------------------------
# 2. LOADING THE DATASET
# --------------------------------------------------

url = "https://raw.githubusercontent.com/BEHCS/DS360_datasets/refs/heads/main/AllProductReviews.csv"

df = pd.read_csv(url)

os.makedirs("data/raw", exist_ok=True)

df.to_csv("data/raw/AllProductReviews.csv", index=False)


# --------------------------------------------------
# 3. INITIAL DATASET EXPLORATION
# --------------------------------------------------

print("Original dataset shape:", df.shape)
print(df.columns)
print(df.head())

print("\nProduct distribution:")
print(df['Product'].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

print("\nRating distribution:")
print(df['ReviewStar'].value_counts().sort_index())

print("\nSample reviews:")
print(df['ReviewBody'].sample(5).to_string(index=False))


# --------------------------------------------------
# 4. FILTERING REQUIRED PRODUCTS
# --------------------------------------------------

selected_df = df[df['Product'].isin([
    'boAt Rockerz 255',
    'JBL T110BT',
    'JBL T205BT',
    'Sennheiser CX 6.0BT'
])].copy()

clean_df = selected_df.drop_duplicates().copy()

print("\nSelected dataset shape:", clean_df.shape)


# --------------------------------------------------
# 5. PRESERVING ORIGINAL REVIEW TEXT
# --------------------------------------------------

clean_df['OriginalBody'] = clean_df['ReviewBody']
clean_df['OriginalTitle'] = clean_df['ReviewTitle']


# --------------------------------------------------
# 6. BRAND MAPPING
# --------------------------------------------------

brand_map = {
    'boAt Rockerz 255': 'boAt',
    'JBL T110BT': 'JBL',
    'JBL T205BT': 'JBL',
    'Sennheiser CX 6.0BT': 'Sennheiser'
}

clean_df['Brand'] = clean_df['Product'].map(brand_map)

print("\nBrand distribution:")
print(clean_df['Brand'].value_counts())


# --------------------------------------------------
# 7. TEXT PREPROCESSING
# --------------------------------------------------

clean_df['ReviewBody'] = (
    clean_df['ReviewBody'].fillna('').astype(str).str.lower().str.strip()
)

clean_df['ReviewTitle'] = (
    clean_df['ReviewTitle'].fillna('').astype(str).str.lower().str.strip()
)

clean_df['ReviewBody'] = clean_df['ReviewBody'].str.replace(
    r'[^a-zA-Z0-9\s]', '', regex=True
)

clean_df['ReviewTitle'] = clean_df['ReviewTitle'].str.replace(
    r'[^a-zA-Z0-9\s]', '', regex=True
)

clean_df['ReviewBody'] = clean_df['ReviewBody'].apply(
    lambda x: re.sub(r'\s+', ' ', x).strip()
)

clean_df['ReviewTitle'] = clean_df['ReviewTitle'].apply(
    lambda x: re.sub(r'\s+', ' ', x).strip()
)


# --------------------------------------------------
# 8. CREATING COMBINED REVIEW TEXT
# --------------------------------------------------

clean_df['ReviewText'] = (
    clean_df['ReviewTitle'] + ' ' +
    clean_df['ReviewBody']
).str.strip()

clean_df = clean_df[clean_df['ReviewText'] != ''].copy()

print("\nFinal cleaned dataset shape:", clean_df.shape)

print("\nMissing values:")
print(clean_df.isnull().sum())

print("\nEmpty review texts:")
print((clean_df['ReviewText'] == '').sum())


# --------------------------------------------------
# 9. VADER SENTIMENT ANALYSIS
# --------------------------------------------------

clean_df['RawReviewText'] = (
    clean_df['OriginalTitle'].fillna('').astype(str) + ' ' +
    clean_df['OriginalBody'].fillna('').astype(str)
).str.strip()

analyzer = SentimentIntensityAnalyzer()

clean_df['SentimentScore'] = clean_df['RawReviewText'].apply(
    lambda x: analyzer.polarity_scores(x)['compound']
)


def classify_sentiment(compound_score):

    if compound_score >= 0.05:
        return "positive"

    elif compound_score <= -0.05:
        return "negative"

    else:
        return "neutral"


clean_df['Sentiment'] = clean_df['SentimentScore'].apply(
    classify_sentiment
)

print("\nOverall sentiment distribution:")
print(clean_df['Sentiment'].value_counts())


# --------------------------------------------------
# 10. BRAND-WISE SENTIMENT ANALYSIS
# --------------------------------------------------

print("\nBrand-wise sentiment counts:")

print(pd.crosstab(
    clean_df['Brand'],
    clean_df['Sentiment']
))


brand_sentiment = pd.crosstab(
    clean_df['Brand'],
    clean_df['Sentiment'],
    normalize='index'
) * 100

print("\nBrand-wise sentiment percentages:")
print(brand_sentiment.round(2))


# --------------------------------------------------
# 11. BRAND-WISE SENTIMENT VISUALISATION
# --------------------------------------------------

brand_sentiment.plot(kind='bar', stacked=True)

plt.title('Brand-wise Sentiment Distribution')
plt.xlabel('Brand')
plt.ylabel('Percentage of Reviews')
plt.legend(title='Sentiment')
plt.tight_layout()



# --------------------------------------------------
# 12. JBL NEGATIVE REVIEW ANALYSIS
# --------------------------------------------------

jbl_negative = clean_df[
    (clean_df['Brand'] == 'JBL') &
    (clean_df['Sentiment'] == 'negative')
].copy()

print("\nSample JBL negative reviews:")
print(jbl_negative['ReviewText'].head())


# --------------------------------------------------
# 13. WORD FREQUENCY ANALYSIS
# --------------------------------------------------

words = ' '.join(jbl_negative['ReviewText']).split()

word_counts = Counter(words)

print("\nTop 20 words before stopword removal:")
print(word_counts.most_common(20))


# --------------------------------------------------
# 14. STOPWORD REMOVAL
# --------------------------------------------------

stop_words = set(stopwords.words('english'))

filtered_words = [
    word for word in words
    if word not in stop_words
]

word_counts = Counter(filtered_words)

print("\nTop 20 words after stopword removal:")
print(word_counts.most_common(20))


# --------------------------------------------------
# 15. BIGRAM ANALYSIS
# --------------------------------------------------

all_bigrams = []

for review in jbl_negative['ReviewText']:

    review_words = review.split()

    filtered_review_words = [
        word for word in review_words
        if word not in stop_words
    ]

    review_bigrams = list(
        ngrams(filtered_review_words, 2)
    )

    all_bigrams.extend(review_bigrams)


bigram_counts = Counter(all_bigrams)

print("\nTop 20 bigrams in JBL negative reviews:")
print(bigram_counts.most_common(20))


complaint_keywords = {

    'Sound Quality': [
        'sound', 'audio', 'bass', 'volume',
        'noise', 'clarity', 'distortion'
    ],

    'Battery and Durability': [
        'battery', 'charging', 'stopped working',
        'not working', 'dead', 'durable',
        'durability', 'damage', 'damaged',
        'broken', 'battery life'
    ],

    'Comfort and Fit': [
        'comfort', 'comfortable', 'uncomfortable',
        'fit', 'ergonomic', 'ear pain',
        'painful', 'hurt', 'pain'
    ],

    'Connectivity': [
        'bluetooth', 'connection', 'connectivity',
        'pairing', 'disconnect'
    ],

    'Value for Money': [
        'price', 'money', 'expensive', 'worth',
        'cost', 'overpriced', 'waste of money'
    ],

    'Product Quality': [
        'build quality', 'product quality',
        'quality is', 'poor quality',
        'bad quality', 'low quality',
        'defective', 'faulty'
    ]
}
def categorize_complaint(review):
    categories = []

    for category, keywords in complaint_keywords.items():
        for keyword in keywords:
            if keyword in review:
                categories.append(category)
                break

    if len(categories) == 0:
        return 'Other'

    return ', '.join(categories)


jbl_negative['ComplaintCategory'] = (
    jbl_negative['ReviewText'].apply(categorize_complaint)
)

print("\nJBL Complaint Category Distribution:")
print(jbl_negative['ComplaintCategory'].value_counts()) 
boat_negative = clean_df[
    (clean_df['Brand'] == 'boAt') &
    (clean_df['Sentiment'] == 'negative')
].copy()

sennheiser_negative = clean_df[
    (clean_df['Brand'] == 'Sennheiser') &
    (clean_df['Sentiment'] == 'negative')
].copy()

boat_negative['ComplaintCategory'] = (
    boat_negative['ReviewText'].apply(categorize_complaint)
)

sennheiser_negative['ComplaintCategory'] = (
    sennheiser_negative['ReviewText'].apply(categorize_complaint)
)

# Store complaint categories in the main dataset as well.
# Positive and neutral reviews are marked as Not Applicable.
clean_df['ComplaintCategory'] = 'Not Applicable'

clean_df.loc[jbl_negative.index, 'ComplaintCategory'] = (
    jbl_negative['ComplaintCategory']
)
clean_df.loc[boat_negative.index, 'ComplaintCategory'] = (
    boat_negative['ComplaintCategory']
)
clean_df.loc[sennheiser_negative.index, 'ComplaintCategory'] = (
    sennheiser_negative['ComplaintCategory']
)

print("\nboAt Complaint Distribution:")
print(boat_negative['ComplaintCategory'].value_counts())

print("\nSennheiser Complaint Distribution:")
print(sennheiser_negative['ComplaintCategory'].value_counts())

def get_complaint_counts(df):
    return (
        df['ComplaintCategory']
        .str.split(', ')
        .explode()
        .value_counts()
    )


jbl_counts = get_complaint_counts(jbl_negative)
boat_counts = get_complaint_counts(boat_negative)
sennheiser_counts = get_complaint_counts(sennheiser_negative)

comparison = pd.DataFrame({
    'JBL': jbl_counts,
    'boAt': boat_counts,
    'Sennheiser': sennheiser_counts
}).fillna(0).astype(int)

negative_totals = pd.Series({
    'JBL': len(jbl_negative),
    'boAt': len(boat_negative),
    'Sennheiser': len(sennheiser_negative)
})

complaint_percentage = (
    comparison.div(negative_totals, axis=1) * 100
)

print("\nBrand-wise Complaint Percentages:")
print(complaint_percentage.round(2))
sample_reviews = jbl_negative[
    ['ReviewText', 'ComplaintCategory']
].sample(10, random_state=42)

print("\nSample JBL Reviews and Their Categories:")
print(sample_reviews.to_string(index=False))

# --------------------------------------------------
# 17. SAVING FINAL PROCESSED DATASET
# --------------------------------------------------

os.makedirs("data/processed", exist_ok=True)

clean_df.to_csv(
    "data/processed/cleaned_reviews.csv",
    index=False
)

print("\nFinal processed dataset saved successfully.")
print("Final dataset shape:", clean_df.shape)
print("\nComplaint category distribution in the final dataset:")
print(clean_df['ComplaintCategory'].value_counts())

# 18. VISUALISING BRAND-WISE COMPLAINT COMPARISON

complaint_percentage.plot(
    kind='bar',
    figsize=(10, 6)
)

plt.title('Brand-wise Complaint Comparison')
plt.xlabel('Complaint Category')
plt.ylabel('Percentage of Negative Reviews')

plt.xticks(rotation=30)
plt.legend(title='Brand')

plt.tight_layout()
plt.savefig(
    'reports/figures/brand_sentiment.png',
    dpi=300,
    bbox_inches='tight'
)
plt.savefig(
    'reports/figures/brand_complaints.png',
    dpi=300,
    bbox_inches='tight'
)
# 19. PRODUCT-WISE SENTIMENT ANALYSIS

product_sentiment = pd.crosstab(
    clean_df['Product'],
    clean_df['Sentiment'],
    normalize='index'
) * 100

print("\nProduct-wise Sentiment Distribution:")
print(product_sentiment.round(2))
# 20. VISUALISING PRODUCT-WISE SENTIMENT

product_sentiment.plot(
    kind='bar',
    stacked=True,
    figsize=(10, 6)
)

plt.title('Product-wise Sentiment Distribution')
plt.xlabel('Product')
plt.ylabel('Percentage of Reviews')

plt.xticks(rotation=25, ha='right')
plt.legend(title='Sentiment')

plt.tight_layout()

plt.savefig(
    'reports/figures/product_sentiment.png',
    dpi=300,
    bbox_inches='tight'
)

# 21. PRODUCT-WISE COMPLAINT ANALYSIS

negative_reviews = clean_df[
    clean_df['Sentiment'] == 'negative'
].copy()

negative_reviews['ComplaintCategory'] = (
    negative_reviews['ComplaintCategory'].str.split(', ')
)

negative_reviews = negative_reviews.explode('ComplaintCategory')

product_complaints = pd.crosstab(
    negative_reviews['Product'],
    negative_reviews['ComplaintCategory']
)

print("\nProduct-wise Complaint Counts:")
print(product_complaints)

# 22. PRODUCT-WISE COMPLAINT PERCENTAGES

negative_totals = (
    clean_df[clean_df['Sentiment'] == 'negative']
    .groupby('Product')
    .size()
)

product_complaint_percentage = (
    product_complaints.div(negative_totals, axis=0) * 100
)

print("\nProduct-wise Complaint Percentages:")
print(product_complaint_percentage.round(2))


# 23. PRODUCT-WISE COMPLAINT VISUALISATION

product_complaint_percentage.plot(
    kind='bar',
    figsize=(13, 7)
)

plt.title('Product-wise Complaint Comparison')
plt.xlabel('Products')
plt.ylabel('Percentage of Negative Reviews')

plt.xticks(rotation=20, ha='right')
plt.legend(title='Complaint Categories', bbox_to_anchor=(1.02, 1))

plt.tight_layout()

plt.savefig(
    'reports/figures/product_complaints.png',
    dpi=300,
    bbox_inches='tight'
)

# 24. CONSOLIDATED BRAND HEALTH SUMMARY

brand_health_summary = pd.DataFrame({

    'Positive Sentiment (%)': brand_sentiment['positive'],

    'Negative Sentiment (%)': brand_sentiment['negative'],

    'Top Complaint Category': complaint_percentage.idxmax(axis=0),

    'Top Complaint Percentage (%)': complaint_percentage.max(axis=0)

})

print("\nCONSOLIDATED BRAND HEALTH SUMMARY:")
print(brand_health_summary.round(2)) 

# 25. EXPORTING BRAND HEALTH SUMMARY

brand_health_summary.to_csv(
    'reports/brand_health_summary.csv'
)

print("\nBrand Health Summary saved successfully!")