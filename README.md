# CREDITPULSE – Credit Portfolio Segmentation and Risk Analysis

## Project Overview

CREDITPULSE is a data analytics and machine learning project designed to analyse loan portfolios, identify borrower segments, and understand historical credit risk patterns.

The project uses unsupervised machine learning techniques to group borrowers and explore differences in their credit risk profiles.

## Project Objectives

- Analyse loan portfolio characteristics.
- Identify borrower segments using clustering.
- Study historical default patterns across clusters.
- Detect unusual observations.
- Compare different clustering algorithms.
- Present insights through an interactive dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Plotly
- PCA, K-Means, Hierarchical Clustering and DBSCAN
- Isolation Forest
- t-SNE and UMAP

## Machine Learning Workflow

1. Data loading and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering
5. Feature scaling
6. Dimensionality reduction using PCA
7. Clustering using K-Means, Hierarchical Clustering and DBSCAN
8. Anomaly detection using Isolation Forest
9. Cluster profiling and historical default analysis
10. Interactive dashboard development

## Dashboard Features

The CREDITPULSE Streamlit dashboard includes six sections:

1. **Executive Overview** – Portfolio KPIs and summary insights.
2. **Borrower Segmentation** – Analysis of borrower clusters.
3. **Credit Risk Intelligence** – Historical default patterns and risk analysis.
4. **Model Performance** – Comparison of clustering models.
5. **Business Insights** – Portfolio-level observations.
6. **Data & Methodology** – Dataset and project methodology.

## Project Structure

```text
Credit_Portfolio_Segmentation/
│
├── Credit_Portfolio_Analysis.ipynb
├── app.py
├── requirements.txt
├── README.md
│
└── dashboard_data/
    ├── credit_portfolio_dashboard_data.csv.gz
    ├── full_cluster_risk_profile.csv
    └── model_comparison.csv
```

## How to Run the Dashboard

### Step 1: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 2: Navigate to the project folder

```bash
cd Credit_Portfolio_Segmentation
```

### Step 3: Run Streamlit

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

## Important Note

This project uses unsupervised clustering to segment borrowers. Historical default rates are used to analyse the risk characteristics of the resulting clusters. It is not a supervised model for predicting future loan defaults.

The original dataset and generated dashboard data files are not included in this repository. They must be obtained and generated locally before running the dashboard.

## Project Outcome

CREDITPULSE provides an interactive way to explore borrower segmentation, historical credit risk patterns, and clustering model comparisons, supporting data-driven portfolio analysis.