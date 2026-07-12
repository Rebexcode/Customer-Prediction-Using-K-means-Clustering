# Customer Prediction Using K-Means Clustering

## Overview

This project applies **K-Means Clustering** (an unsupervised machine learning algorithm) to segment mall customers based on purchasing behavior.  
Using customer **Annual Income** and **Spending Score**, the model identifies groups of similar customers that can support business decisions such as targeted marketing and campaign planning.

This repository is designed to be:

- Easy to understand for portfolio/recruiter review
- Technically clear enough for data science learners and practitioners

---

## Problem Statement

Businesses often have customer data but no predefined labels indicating customer types.  
The goal is to discover natural customer segments from raw data and visualize those segments clearly.

In this project, clustering is used to answer:

- Which customers have similar spending patterns?
- How can customers be grouped by income and spending behavior?
- What segments might be useful for marketing strategy?

---

## Dataset

The project uses the `Mall_Customers.csv` dataset.

### Features used for clustering

- **Annual Income (k$)**
- **Spending Score (1–100)**

In the notebook, these correspond to:

```python
X = df.iloc[:, [3, 4]].values
```

So clustering is performed in a 2D feature space (income vs spending).

---

## Approach

### 1) Data Preparation
- Load dataset with `pandas`
- Extract relevant features for clustering

### 2) Optimal Cluster Selection (Elbow Method)
- Train K-Means for `k = 1` to `10`
- Record **WCSS** (Within-Cluster Sum of Squares)
- Plot WCSS vs number of clusters
- Choose the elbow point (in this project, `k = 5`)

### 3) Model Training
- Train final K-Means model with:
  - `n_clusters=5`
  - `init='k-means++'`
  - `random_state=42`

### 4) Visualization
- Plot customer points by predicted cluster
- Plot centroids to show cluster centers
- Interpret resulting customer segments

---

## Results Summary

The model partitions customers into five distinct groups in the income-spending space.  
Common segment patterns in this dataset typically include combinations like:

- High income / high spending
- High income / low spending
- Low income / high spending
- Low income / low spending
- Medium income / medium spending

These segments can help businesses tailor pricing, promotions, and retention strategies.

---

## Tech Stack

- **Python 3**
- **pandas**
- **numpy**
- **matplotlib**
- **scikit-learn**
- **Jupyter Notebook / Google Colab**

Install dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn
```

---

## Repository Structure

```text
Customer-Prediction-Using-K-means-Clustering/
├── customer_prediction_using_k_means_clustering.ipynb
├── Mall_Customers.csv
└── README.md
```

---

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/Rebexcode/Customer-Prediction-Using-K-means-Clustering.git
cd Customer-Prediction-Using-K-means-Clustering
```

2. Install required packages:

```bash
pip install pandas numpy matplotlib scikit-learn
```

3. Ensure `Mall_Customers.csv` is in the project root folder.

4. Open and run:

- `customer_prediction_using_k_means_clustering.ipynb`

You can run it in Jupyter Notebook, JupyterLab, or Google Colab.

---

## Key Code Snippet

```python
from sklearn.cluster import KMeans

# Elbow method to find optimal k
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Train final model
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)
```

---

## Interpretation and Business Value

Customer segmentation helps transform raw data into actionable strategy:

- Identify high-value customer groups
- Personalize campaigns by segment
- Improve marketing ROI
- Support customer retention planning

Even as a simple 2-feature clustering project, this workflow reflects a standard unsupervised learning pipeline used in real analytics settings.

---

## Limitations

- Only two features are used; richer segmentation may require more variables (age, gender, purchase history, frequency, etc.).
- Elbow method can be subjective in some datasets.
- K-Means assumes roughly spherical clusters and can be sensitive to outliers.

---

## Future Improvements

- Apply feature scaling explicitly and compare outcomes
- Add cluster validation metrics:
  - Silhouette Score
  - Davies-Bouldin Index
- Compare with other clustering algorithms:
  - Hierarchical Clustering
  - DBSCAN
  - Gaussian Mixture Models
- Build an interactive dashboard for cluster exploration

---

## Learning Outcomes

This project demonstrates:

- Practical unsupervised ML workflow
- Cluster selection using elbow analysis
- K-Means model training and inference
- Cluster visualization and interpretation
- Translating model output into business insight

---
