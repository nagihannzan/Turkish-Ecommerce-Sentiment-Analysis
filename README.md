# Turkish E-Commerce Sentiment Analysis

## 📌 Project Overview

This project is a mini **Natural Language Processing (NLP)** system developed to analyze customer reviews in an e-commerce platform.

The system classifies product reviews as **positive** or **negative** and identifies which words contribute most to each classification decision.

The main goal is to transform raw customer comments into meaningful insights that can help businesses monitor customer satisfaction and identify products with potential quality issues.

## 🎯 Project Objectives

- Analyze customer reviews automatically.
- Classify reviews as positive or negative.
- Identify words that influence sentiment predictions.
- Monitor customer satisfaction across different products.
- Detect recurring positive and negative feedback.
- Generate product-based sentiment summaries.

## ⚙️ Project Workflow

The project implements an end-to-end NLP pipeline:

**Raw Text → Text Preprocessing → Tokenization → Stop Word Removal → Normalization → Numerical Representation → Sentiment Scoring → Prediction → Interpretation**

### 1. Data Validation
- Remove duplicate records.
- Check missing or empty product names and reviews.
- Validate sentiment labels.

### 2. Text Preprocessing
- Convert text to lowercase.
- Remove punctuation.
- Tokenize sentences into individual words.
- Remove unnecessary stop words.
- Apply basic suffix normalization.

### 3. Numerical Representation – Bag of Words (BoW)

Convert processed comments into numerical vectors based on word frequencies and create a Bag of Words matrix.

### 4. Word-Level Sentiment Scoring

Calculate positive and negative word probabilities using Laplace smoothing.

A logarithmic sentiment score is generated for each word to measure its association with positive or negative reviews.

### 5. Sentiment Prediction

Predict the sentiment of a review by summing the sentiment scores of its words.

- Total score ≥ 0 → Positive
- Total score < 0 → Negative

### 6. Prediction Interpretation

Identify the words that contribute most to each prediction by examining their individual sentiment scores.

This makes the classification process more interpretable and helps understand why a review is classified as positive or negative.

### 7. Model Evaluation

Evaluate classification performance using Accuracy by comparing predicted labels with actual sentiment labels.

### 8. Product-Based Sentiment Analysis

Generate summaries for each product, including:

- Number of positive reviews.
- Number of negative reviews.
- Positive review percentage.
- Negative review percentage.
- Total review count.

### 9. Keyword Analysis

Extract the strongest positive and negative keywords to identify recurring sentiment patterns in customer feedback.

## 📊 Dataset

The project uses a sample dataset containing 12 Turkish customer reviews across 6 e-commerce product categories.

Each record includes:

- `id`: Unique review identifier.
- `product`: Product name.
- `text`: Customer review.
- `label`: Actual sentiment (positive/negative).

## 🛠️ Technologies Used

- Python
- Pandas
- String
- Math

## 🚀 How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/your-username/Turkish-Ecommerce-Sentiment-Analysis.git
   ```

2. Install the required library:

   ```bash
   pip install pandas
   ```

3. Run the project:

   ```bash
   python sentiment_analysis.py
   ```

## 🔮 Future Improvements

- Expand the dataset with real customer reviews.
- Improve Turkish word normalization and stemming.
- Add Precision, Recall and F1-score metrics.
- Introduce separate training and test datasets.
- Compare different sentiment classification algorithms.
- Develop visual dashboards for product sentiment analysis.

## 👩‍💻 Author

**Nagihan Zan**

Developed as part of my Data Science and Artificial Intelligence learning journey.
