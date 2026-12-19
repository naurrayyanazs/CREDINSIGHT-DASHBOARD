
# CREDINSIGHT
### Credit Card Customer Analytics Dashboard

CREDINSIGHT is an interactive customer analytics dashboard designed to explore credit card customer behavior and uncover meaningful business insights.

The project applies data analytics and machine learning techniques to identify customer segments, analyze purchasing activity, and discover associations between customer behaviors.

## Project Overview

This project uses the Credit Card Dataset for Clustering (CC GENERAL), containing 8,950 customer records and 18 variables.

The analysis focuses on three main approaches:

- Customer Segmentation
- Customer Activity Analysis
- Association Rule Mining

## Analytical Methods

### 1. Customer Segmentation
- K-Means Clustering
- Agglomerative Hierarchical Clustering (AHC)
- Robust Scaling
- Principal Component Analysis (PCA)
- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index

### 2. Customer Activity Analysis
Rule-Based Classification using:
- Purchase Frequency
- Number of Purchase Transactions

### 3. Association Rule Mining
- FP-Growth Algorithm
- Support
- Confidence
- Lift

## Key Findings

- Three customer segments were identified using K-Means.
- Customer activity was classified into five categories.
- FP-Growth was used to identify recurring customer behavior patterns.
- K-Means and AHC results were compared using internal clustering evaluation metrics.

## Dashboard Features

- Customer Overview
- Customer Segmentation
- Customer Activity Analysis
- Association Rules
- Individual Customer Explorer

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- Plotly
- Mlxtend
- Streamlit

## Dataset

Credit Card Dataset for Clustering (CC GENERAL).

The dataset is used for academic and analytical purposes.

## Installation

Clone this repository:

```bash
git clone YOUR_REPOSITORY_URL
cd CREDINSIGHT-DASHBOARD
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Repository Structure

```text
CREDINSIGHT-DASHBOARD/
│
├── app.py
├── CC GENERAL.csv
├── requirements.txt
├── README.md
│
└── assets/
    └── style.css
```

## Project Purpose

CREDINSIGHT aims to transform customer data into understandable analytical insights that can support customer understanding and business decision-making.
