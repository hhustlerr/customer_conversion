# Customer Conversion Prediction

A machine learning project to predict whether a customer will convert based on demographic information, browsing behaviour, engagement, traffic source, and campaign-related features.

## 📌 Project Overview

The objective of this project is to identify customers who are more likely to convert and understand the factors associated with customer conversion.

The project includes exploratory data analysis, data preprocessing, feature engineering, multiple classification models, model evaluation, and probability threshold optimization.

## 📊 Dataset

The dataset contains **10,000 customer records** with information related to:

- Age
- Income
- City Tier
- Device Type
- Traffic Source
- Pages Viewed
- Products Viewed
- Time on Site
- Previous Purchases
- Discount Seen
- Browser Version
- Campaign Code

### Target Variable

`Converted`

- `0` → Customer did not convert
- `1` → Customer converted

The dataset contains **10,000 rows and 14 original columns**. Several features contain missing values, including Age, Income, and Time on Site.

## 🔍 Exploratory Data Analysis

The analysis examined:

- Data types and missing values
- Unique values across features
- Numerical and categorical variables
- Customer engagement behaviour
- Conversion distribution
- Relationships between customer attributes and conversion

## 🛠️ Feature Engineering

Additional features were created to capture customer behaviour and engagement:

- `missing_income`
- `missing_time_on_site`
- `Engagement_service`
- `Campaign_freq`
- `Income_per_page`
- `Product_Interest`
- `Discount_Engagement`

These features were designed to capture missingness, engagement, campaign exposure, browsing behaviour, and customer interest.

## ⚙️ Data Preprocessing

The preprocessing pipeline included:

- Handling numerical and categorical features
- One-hot encoding for categorical variables
- Standard scaling for numerical variables
- Train-test split
- Pipeline-based preprocessing using Scikit-learn

Categorical variables included:

- Device Type
- Traffic Source

## 🤖 Machine Learning Models

Three classification models were evaluated:

1. **Logistic Regression**
2. **XGBoost Classifier**
3. **CatBoost Classifier**

### Model Performance

| Model | Accuracy | F1 Score | ROC-AUC |
|------|----------|----------|---------|
| Logistic Regression | 70.30% | 0.365 | 0.737 |
| XGBoost | 67.15% | 0.391 | 0.682 |
| CatBoost | — | 0.399 | — |

The models showed relatively low recall for the positive conversion class at the default 0.50 threshold, motivating further threshold analysis.

## 🎯 Threshold Optimization

Since conversion prediction is a classification problem where correctly identifying potential converters is important, different probability thresholds were evaluated using the **F1 score**.

For Logistic Regression, the F1 score improved from:

- **0.365 at threshold 0.50**
- **0.580 at threshold 0.28**

At the optimized threshold of **0.28**:

- **F1 Score:** 0.580
- **Accuracy:** 65.80%
- **Precision (Converted):** 0.47
- **Recall (Converted):** 0.77

The lower threshold substantially improved recall for the conversion class, making the model more suitable when identifying potential converters is prioritized.

## 💡 Key Takeaways

- Customer conversion can be modeled using demographic, engagement, browsing, and campaign-related features.
- Default classification thresholds may not be optimal for imbalanced classification problems.
- Threshold tuning significantly improved the F1 score for the conversion class.
- Logistic Regression achieved a **ROC-AUC of 0.737** and reached an **F1 score of 0.580** after threshold optimization.
- Feature engineering around engagement, campaign frequency, product interest, and missingness provided additional behavioural signals.

## 💻 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- CatBoost
- Matplotlib
- Seaborn
- Jupyter Notebook

## 📁 Project Structure

```text
Customer-Conversion-Prediction/
│
├── Customer_Conversion.ipynb
├── README.md
└── data/
    ├── train.csv
    ├── public_test.csv
    └── private_test.csv

## 🚀 Future Improvements

- Hyperparameter tuning
- Cross-validation
- Feature importance and model explainability
- ROC-AUC and Precision-Recall curve analysis
- Probability calibration
- Deployment as an interactive prediction application

## 👩‍💻 Author

**Prachi Mittal**
