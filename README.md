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
├── reports/
│   ├── figures/
│   │   ├── brand_sentiment.png
│   │   ├── brand_complaints.png
│   │   ├── product_sentiment.png
│   │   └── product_complaints.png
│   │
│   └── brand_health_summary.csv
│
├── app.py
├── datacleaning.py
├── requirements.txt
└── README.md
```
## Installation and Execution

Follow these steps to run the project locally.

### 1. Clone the repository

```bash
git clone https://github.com/iamskj/aibrandhealthtracker.git
```

### 2. Navigate to the project directory

```bash
cd aibrandhealthtracker
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install the required dependencies

```bash
pip install -r requirements.txt
```

### 5. Generate the processed dataset

Run the data-cleaning script:

```bash
python datacleaning.py
```

### 6. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at the local Streamlit URL.

## Limitations

- VADER is a lexicon-based sentiment analysis tool and may not fully understand sarcasm, context, or complex expressions.
- Complaint categorisation is based on predefined keywords and may miss complaints expressed using different terminology.
- Sentiment scores are automated estimates and may not always reflect the customer's actual satisfaction.
- A single negative review can match multiple complaint categories.

## Future Improvements

- Implement trained machine-learning models for sentiment classification.
- Explore TF-IDF and other advanced text-feature extraction techniques.
- Improve complaint detection using advanced NLP methods.
- Expand the analysis to additional brands and products.
- Introduce aspect-based sentiment analysis.
- Incorporate time-based analysis to track changes in customer perception.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Regular Expressions | Text cleaning |
| NLTK | Natural Language Processing |
| VADER Sentiment | Rule-based sentiment analysis |
| Matplotlib | Data visualisation |
| Plotly | Interactive charts |
| Streamlit | Interactive dashboard development |
| Git & GitHub | Version control and project hosting |
| VS Code | Development environment |

## Project Roadmap
## Project Roadmap

The project has progressed through the following stages:

- [x] Dataset collection and inspection.
- [x] Product filtering and duplicate removal.
- [x] Text cleaning and preprocessing.
- [x] VADER-based sentiment analysis.
- [x] Keyword-based complaint categorisation.
- [x] Brand-wise and product-wise sentiment comparison.
- [x] Comparative brand health summary.
- [x] Interactive Streamlit dashboard development.
- [x] Dedicated boAt brand analysis.
- [ ] Further improvements using machine-learning-based classification.

## Current Status

**Core project implementation completed.**

The project currently includes a complete data-processing pipeline, sentiment analysis, complaint categorisation, comparative brand analysis, and an interactive Streamlit dashboard.

Further improvements can include advanced NLP techniques, trained machine-learning models, and expanded product coverage.
## Key Findings

### Brand Sentiment Comparison

| Brand | Positive Sentiment | Negative Sentiment |
|---|---:|---:|
| Sennheiser | 78.84% | 16.57% |
| boAt | 68.78% | 27.32% |
| JBL | 54.88% | 36.41% |

**Observations:**
- Sennheiser recorded the highest positive sentiment.
- boAt ranked second in positive sentiment.
- JBL recorded the highest negative sentiment among the three brands.

### boAt Brand Deep Dive

As boAt is the focal brand of this project, additional analysis was performed on boAt Rockerz 255.

- Positive sentiment: 68.78%
- Negative sentiment: 27.32%
- Most prominent complaint category: Battery and Durability (46.89%).

This indicates that battery and durability-related feedback deserves particular attention in boAt's product improvement efforts.

*Note: Complaint percentages are calculated from negative reviews matching category keywords. A review may match multiple categories, so percentages are not mutually exclusive.*
## Dashboard Features

The project includes an interactive dashboard developed using Streamlit and Plotly.

Key features include:

- **Overall Statistics:** Displays total reviews and sentiment-related metrics.
- **Interactive Filters:** Filter customer reviews by brand and product.
- **Sentiment Analysis:** Visualises positive, negative, and neutral customer sentiment.
- **Complaint Analysis:** Identifies recurring customer complaints across different brands.
- **Product Comparison:** Compares sentiment and complaint patterns across individual products.
- **Competitor Analysis:** Provides a comparative overview of boAt, JBL, and Sennheiser.
- **boAt Deep Dive:** Dedicated analysis of boAt Rockerz 255, including sentiment and complaint patterns.
- **Customer Review Explorer:** Allows users to explore reviews based on selected filters.
- **CSV Export:** Enables downloading filtered review data for further analysis.

## Expected Outcome

The project demonstrates how unstructured customer feedback can be transformed into meaningful insights about brand perception, customer satisfaction, and product-related complaints.

It aims to help brands identify areas for improvement and make more informed, data-driven decisions.

## Author

**Sudarshan Kumar Jha**

GitHub: [@iamskj](https://github.com/iamskj)

---

*AI Brand Health Tracker — Turning customer feedback into actionable business insights.*

Developed as part of the **BSAC Winter Lab Project**.
