
# Importing the required libraries
import pandas as pd
import re
import os

# --------------------------------------------------
# 1. LOADING THE DATASET
# --------------------------------------------------

# URL of the original dataset stored on GitHub
url = "https://raw.githubusercontent.com/BEHCS/DS360_datasets/refs/heads/main/AllProductReviews.csv"

# Reading the CSV file using Pandas
df = pd.read_csv(url)

# Creating a directory to store the original dataset
os.makedirs("data/raw", exist_ok=True)

# Saving the original dataset locally
df.to_csv("data/raw/AllProductReviews.csv", index=False)

# --------------------------------------------------
# 2. INITIAL DATASET EXPLORATION
# --------------------------------------------------

# Checking the dimensions of the dataset
print(df.shape)

# Displaying the column names
print(df.columns)

# Displaying the first five records
print(df.head())

# Checking the number of reviews for each product
print(df['Product'].value_counts())

# Checking missing values in each column
print(df.isnull().sum())

# Checking the number of duplicate records
print(df.duplicated().sum())

# Checking the distribution of customer ratings
print(df['ReviewStar'].value_counts().sort_index())

# Randomly displaying five customer reviews
print(df['ReviewBody'].sample(5).to_string(index=False))

# --------------------------------------------------
# 3. FILTERING THE REQUIRED PRODUCTS
# --------------------------------------------------

# Selecting only the four products relevant to our project
selected_df = df[df['Product'].isin([
    'boAt Rockerz 255',
    'JBL T110BT',
    'JBL T205BT',
    'Sennheiser CX 6.0BT'
])]

# Checking the dimensions and product distribution after filtering
print(selected_df.shape)
print(selected_df['Product'].value_counts())

# Checking duplicate records in the selected dataset
print(selected_df.duplicated().sum())

# Removing duplicate records and creating an independent copy
clean_df = selected_df.drop_duplicates().copy()

# --------------------------------------------------
# 4. PRESERVING THE ORIGINAL REVIEW TEXT
# --------------------------------------------------

# Keeping copies of the original review title and body
# These will be useful for sentiment analysis using VADER
clean_df['OriginalBody'] = clean_df['ReviewBody']
clean_df['OriginalTitle'] = clean_df['ReviewTitle']

print(clean_df.shape)
print(clean_df.duplicated().sum())

# --------------------------------------------------
# 5. CREATING THE BRAND COLUMN
# --------------------------------------------------

# Mapping individual products to their respective brands
brand_map = {
    'boAt Rockerz 255': 'boAt',
    'JBL T110BT': 'JBL',
    'JBL T205BT': 'JBL',
    'Sennheiser CX 6.0BT': 'Sennheiser'
}

# Creating a new Brand column using the product-to-brand mapping
clean_df['Brand'] = clean_df['Product'].map(brand_map)

# Checking the resulting data and brand distribution
print(clean_df.head())
print(clean_df['Brand'].value_counts())

# Checking whether any product failed to map to a brand
print(clean_df['Brand'].isnull().sum())

# --------------------------------------------------
# 6. TEXT PREPROCESSING
# --------------------------------------------------

# Converting review bodies and titles into lowercase
clean_df['ReviewBody'] = clean_df['ReviewBody'].str.lower()
clean_df['ReviewTitle'] = clean_df['ReviewTitle'].str.lower()

# Removing leading and trailing whitespace
clean_df['ReviewBody'] = clean_df['ReviewBody'].str.strip()
clean_df['ReviewTitle'] = clean_df['ReviewTitle'].str.strip()

print(clean_df['ReviewTitle'].head())

# Removing punctuation and unwanted special characters
# Letters, numbers and whitespace are retained
clean_df['ReviewBody'] = clean_df['ReviewBody'].str.replace(
    r'[^a-zA-Z0-9\s]', '', regex=True
)

clean_df['ReviewTitle'] = clean_df['ReviewTitle'].str.replace(
    r'[^a-zA-Z0-9\s]', '', regex=True
)

# Replacing multiple consecutive whitespace characters with a single space
clean_df['ReviewBody'] = clean_df['ReviewBody'].apply(
    lambda x: re.sub(r'\s+', ' ', x).strip()
)

clean_df['ReviewTitle'] = clean_df['ReviewTitle'].apply(
    lambda x: re.sub(r'\s+', ' ', x).strip()
)

# Checking the cleaned review text
print(clean_df['ReviewBody'].head())
print(clean_df['ReviewTitle'].head())

# --------------------------------------------------
# 7. DATA QUALITY CHECKS
# --------------------------------------------------

# Checking missing values after text preprocessing
print(clean_df.isnull().sum())

# Counting reviews with empty review bodies
print((clean_df['ReviewBody'].str.strip() == '').sum())

# Checking the rating distribution again
print(clean_df['ReviewStar'].value_counts().sort_index())

# Displaying records with empty review bodies for inspection
print(
    clean_df[clean_df['ReviewBody'].str.strip() == '']
    [['ReviewTitle', 'Product', 'Brand']]
)

# --------------------------------------------------
# 8. CREATING THE COMBINED REVIEW TEXT
# --------------------------------------------------

# Combining the review title and review body into one column
# fillna() handles any missing text values
clean_df['ReviewText'] = (
    clean_df['ReviewTitle'].fillna('') + ' ' +
    clean_df['ReviewBody'].fillna('')
).str.strip()

# Removing records where both the title and body are empty
clean_df = clean_df[clean_df['ReviewText'] != ''].copy()

# --------------------------------------------------
# 9. SAVING THE CLEANED DATASET
# --------------------------------------------------

# Creating a directory for the processed dataset
os.makedirs("data/processed", exist_ok=True)

# Exporting the cleaned dataset as a CSV file
clean_df.to_csv(
    "data/processed/cleaned_reviews.csv",
    index=False
)

# --------------------------------------------------
# 10. FINAL VALIDATION
# --------------------------------------------------

# Checking the final dimensions
print(clean_df.shape)

# Checking missing values in the final dataset
print(clean_df.isnull().sum())

# Confirming that no empty combined reviews remain
print((clean_df['ReviewText'] == '').sum())

# Checking the final distribution of reviews across brands
print(clean_df['Brand'].value_counts())
