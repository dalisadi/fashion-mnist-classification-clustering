# 👕 Fashion-MNIST Classification & Clustering

## Project Overview

This project was developed by Dalia SADI and Nehir Yuksekkaya as part of a Machine Learning course during our Bachelor's Degree in Computer Science at Sorbonne University.

The objective was to implement and evaluate supervised and unsupervised Machine Learning algorithms on the Fashion-MNIST dataset.

The project covers the complete Machine Learning workflow:

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Dimensionality reduction
- Classification
- Clustering
- Performance evaluation

---

## Dataset

Fashion-MNIST is a benchmark dataset composed of grayscale images representing fashion products.

### Dataset Characteristics

- 60,000 training images
- 10,000 test images
- 10 clothing categories
- 28 × 28 grayscale pixels
- Balanced classes

Examples of categories:

- T-Shirt / Top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle Boot

---

## Project Objectives

The main objectives of this project were:

- Prepare and clean image data
- Analyze high-dimensional datasets
- Apply dimensionality reduction techniques
- Implement supervised learning algorithms
- Explore unsupervised learning methods
- Compare model performance using statistical metrics

---

# Supervised Learning

Several classification algorithms were implemented and evaluated.

## Perceptron

Implementation of a linear classifier for multi-class image classification.

### Tasks Performed

- Model training
- Hyperparameter experimentation
- Performance evaluation

---

## K-Nearest Neighbors (KNN)

Distance-based classification algorithm used as a baseline model.

### Tasks Performed

- Distance computation
- Neighbor selection
- Prediction analysis

---

## Decision Trees

Tree-based classification model for image categorization.

### Tasks Performed

- Tree construction
- Prediction analysis
- Model comparison

---

## Bagging

Ensemble learning approach used to improve model robustness and predictive performance.

### Tasks Performed

- Multiple classifier aggregation
- Variance reduction
- Performance comparison

---

# Unsupervised Learning

## K-Means Clustering

Implementation of the K-Means clustering algorithm to discover natural groupings within the dataset.

### Objectives

- Explore image similarity
- Identify hidden structures
- Analyze cluster quality

---

## Hierarchical Clustering

Hierarchical clustering techniques were used to study relationships between observations.

### Objectives

- Cluster visualization
- Similarity analysis
- Dendrogram interpretation

---

# Dimensionality Reduction

## Principal Component Analysis (PCA)

PCA was applied to reduce the dimensionality of the Fashion-MNIST dataset before classification and clustering.

### Benefits

- Reduced computational cost
- Data visualization
- Noise reduction
- Variance analysis

---

# Model Evaluation

Different models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrices

The performance of each approach was compared to identify the most effective methods for Fashion-MNIST classification.

---

# Project Structure

```text
fashion-mnist-classification-clustering
│
├── README.md
├── projet-Yuksekkaya_Sadi.ipynb
│
├── data/
│   ├── fashion-mnist_train.csv
│   └── fashion-mnist_test.csv
│
├── images/
│   ├── pca_projection.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── kmeans_clustering.png
│
└── iads/
    ├── Classifiers.py
    ├── Clustering.py
    ├── evaluation.py
    ├── utils.py
    └── __init__.py
```

## Description of Files

### projet-Yuksekkaya_Sadi.ipynb

Main notebook containing:

- Data preprocessing
- Exploratory analysis
- PCA experiments
- Classification experiments
- Clustering experiments
- Results visualization

### iads/Classifiers.py

Implementation of Machine Learning classification algorithms.

### iads/Clustering.py

Implementation of clustering methods and associated utilities.

### iads/evaluation.py

Evaluation metrics and model comparison functions.

### iads/utils.py

Utility functions for preprocessing and visualization.

---

# Technologies Used

- Python
- NumPy
- Pandas
- Scikit-Learn
- Matplotlib
- Jupyter Notebook
- Git

---

# Skills Demonstrated

This project demonstrates practical experience with:

- Data Cleaning
- Data Analysis
- Machine Learning
- Classification Algorithms
- Clustering Algorithms
- PCA
- Model Evaluation
- Statistical Analysis
- Python Development

---

# Results

## PCA Visualization

![PCA Projection](images/pca_projection.png)

## Model Comparison

![Model Comparison](images/model_comparison.png)

## Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

## Clustering Results

![K-Means Clustering](images/kmeans_clustering.png)


# Authors

- Dalia SADI
- Nehir Yuksekkaya

Bachelor's Degree in Computer Science – Sorbonne University

Admitted to the Master's Degree in Data Science (ISD) – Paris-Saclay University (2026–2028)

📍 Paris, France

📧 sadi.dalia2021@gmail.com

💼 LinkedIn:
https://www.linkedin.com/in/dalia-sadi

🐙 GitHub:
https://github.com/dalisadi

---

⭐ Feel free to explore the repository and discover the different Machine Learning techniques implemented in this project.
