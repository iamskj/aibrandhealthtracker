# AI Brand Health Tracker

An NLP and machine learning project aimed at analysing customer reviews to understand brand perception, customer satisfaction, recurring complaints, and competitive positioning.

Developed as part of the BSAC Winter Lab project.

## Project Objective

The goal is to analyse customer feedback and compare brands within the wireless audio products category.

The initial analysis focuses on:

- **boAt** – boAt Rockerz 255
- **JBL** – JBL T110BT and JBL T205BT
- **Sennheiser** – Sennheiser CX 6.0BT

The project aims to identify customer sentiment, common product-related issues, strengths, weaknesses, and areas where brands can improve.

## Dataset

The project uses a customer-review dataset containing product names, review titles, review descriptions, and star ratings.

**Dataset source:** [AllProductReviews.csv](https://github.com/BEHCS/DS360_datasets/blob/main/AllProductReviews.csv)

Four selected products were extracted from the original dataset for the initial analysis.

## Data Cleaning and Preprocessing

The initial data preparation was performed using Python and Pandas.

The completed steps include:

1. Loading and inspecting the original dataset.
2. Selecting reviews belonging to the four target products.
3. Removing duplicate records.
4. Mapping individual products to their respective brands.
5. Preserving the original review title and body.
6. Normalising review text by converting it to lowercase, removing unnecessary characters, and standardising whitespace.
7. Combining review titles and bodies into a single `ReviewText` column.
8. Removing records with no usable review text.
9. Exporting the cleaned dataset as a CSV file.

## Repository Structure

```text
aibrandhealthtracker/
│
├── data/
│   ├── raw/
│   │   └── AllProductReviews.csv
│   │
│   └── processed/
│       └── cleaned_reviews.csv
│
├── datacleaning.py
└── README.md
```

## Technology Stack

- Python
- Pandas
- Regular Expressions
- Jupyter / VS Code
- Git and GitHub

## Project Roadmap

The following stages are planned:

- Sentiment analysis of customer reviews.
- Feature extraction using TF-IDF.
- Identification of recurring customer complaints and product strengths.
- Comparative brand analysis.
- Visualisation of customer sentiment and brand performance.
- Development of an interactive brand health dashboard.

## Current Status

**Completed:** Dataset selection, product filtering, duplicate removal, brand mapping, text preprocessing, and cleaned dataset export.

**Next Steps**  Sentiment analysis and further NLP-based analysis.

## Expected Outcome

The final project aims to transform unstructured customer reviews into useful insights that can help brands understand customer experiences, identify weaknesses, and make data-driven improvements.
