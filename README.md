# Customer Conversion Prediction

A machine learning project to predict whether a customer is likely to convert based on demographic characteristics, browsing behaviour, engagement, previous purchase history, traffic source, and campaign-related features.

## 📌 Project Overview

The objective of this project is to identify customers with a higher probability of conversion and understand the behavioural factors associated with customer conversion.

The project covers:

* Exploratory Data Analysis (EDA)
* Missing-value analysis
* Feature engineering
* Numerical and categorical preprocessing
* Classification model development
* Model evaluation
* Probability threshold optimization

---

## 📊 Dataset

The training dataset contains **10,000 customer records and 14 original columns**. The features capture customer demographics, browsing behaviour, engagement, marketing information, and conversion outcomes.

### Features

| Feature              | Description                               |
| -------------------- | ----------------------------------------- |
| `User_ID`            | Unique customer identifier                |
| `Age`                | Customer age                              |
| `Income`             | Customer income                           |
| `City_Tier`          | Customer city tier                        |
| `Device_Type`        | Device used by the customer               |
| `Traffic_Source`     | Source through which the customer arrived |
| `Pages_Viewed`       | Number of pages viewed                    |
| `Products_Viewed`    | Number of products viewed                 |
| `Time_On_Site`       | Time spent on the website                 |
| `Previous_Purchases` | Number of previous purchases              |
| `Discount_Seen`      | Whether the customer saw a discount       |
| `Browser_Version`    | Browser version used                      |
| `Campaign_Code`      | Marketing campaign identifier             |
| `Converted`          | Target variable                           |

### Target Variable

`Converted`

* `0` → Customer did not convert
* `1` → Customer converted

---

## 🔍 Exploratory Data Analysis

The analysis included:

* Dataset structure and data types
* Unique-value analysis
* Missing-value analysis
* Numerical and categorical feature identification
* Conversion distribution
* Comparison of conversion rates across missing and non-missing groups
* Analysis of customer engagement variables

The dataset contains missing values in:

* `Age`
* `Income`
* `Time_On_Site`

while the remaining original features are complete.

---

## 🛠️ Feature Engineering

Behavioural and missingness-related features were created to provide additional signals to the models.

### Missingness Features

* `missing_income`
* `missing_time_on_site`

These features indicate whether important customer information was originally missing.

For example:

```python
df['missing_income'] = df['Income'].isnull().astype(int)
```

The analysis also compared conversion rates between customers with missing and non-missing values to determine whether missingness itself could contain predictive information.

### Behavioural Features

Additional engineered features were used to capture:

* Customer engagement
* Campaign exposure
* Income relative to browsing activity
* Product interest
* Discount engagement

---

## ⚙️ Data Preprocessing

The preprocessing workflow included:

* Handling missing numerical values
* Separating numerical and categorical variables
* Encoding categorical variables
* Scaling numerical features where required
* Train-test splitting
* Pipeline-based preprocessing using Scikit-learn

Numerical variables include:

```text
Age
Income
Pages_Viewed
Products_Viewed
Time_On_Site
Previous_Purchases
```

Categorical/discrete variables include:

```text
City_Tier
Device_Type
Traffic_Source
Discount_Seen
Browser_Version
Campaign_Code
```

The dataset contains **3 categorical/object columns initially identified as non-numeric?**

> Note: `City_Tier`, `Discount_Seen`, `Browser_Version`, and `Campaign_Code` are stored as numeric values in the source dataset, while `Device_Type` and `Traffic_Source` are object/string variables.

---

## 🤖 Machine Learning Models

Three classification algorithms were evaluated:

### 1. Logistic Regression

Used as a baseline classification model and provides interpretable probability estimates.

### 2. XGBoost Classifier

A gradient-boosting model capable of capturing nonlinear relationships and feature interactions.

### 3. CatBoost Classifier

A gradient-boosting algorithm designed to work effectively with categorical features.

---

## 📈 Model Evaluation

Models were evaluated using classification metrics such as:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

Because the objective is to identify potential converters, **F1 score and recall for the positive class** are particularly important.

### Model Performance

| Model               | Accuracy | F1 Score | ROC-AUC |
| ------------------- | -------: | -------: | ------: |
| Logistic Regression |   70.30% |    0.365 |   0.737 |
| XGBoost             |   67.15% |    0.391 |   0.682 |
| CatBoost            |        — |    0.399 |       — |

---

## 🎯 Probability Threshold Optimization

A default classification threshold of `0.50` is not always optimal, particularly when the goal is to identify as many potential converters as possible.

Therefore, different probability thresholds were evaluated using the **F1 score**.

For Logistic Regression:

| Threshold |  F1 Score |
| --------: | --------: |
|      0.50 |     0.365 |
|  **0.28** | **0.580** |

At the optimized threshold of **0.28**, the model achieved:

* **F1 Score:** 0.580
* **Accuracy:** 65.80%
* **Precision:** 0.47
* **Recall:** 0.77

The lower threshold increased recall, allowing the model to identify a larger proportion of potential converters.

---

## 💡 Key Insights

* Customer conversion can be predicted using demographic, engagement, browsing, and marketing-related variables.
* Customer engagement signals such as pages viewed, products viewed, and time spent on site can provide useful behavioural information.
* Missingness itself can contain information about customer behaviour and was therefore represented using additional indicator variables.
* A default probability threshold of 0.50 was not optimal for the conversion objective.
* Threshold optimization substantially improved the F1 score of Logistic Regression from **0.365 to 0.580**.
* At the optimized threshold, recall increased to **0.77**, making the model more suitable when identifying potential converters is prioritized.

---

## 🧰 Tech Stack

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **XGBoost**
* **CatBoost**
* **Matplotlib**
* **Seaborn**
* **Jupyter Notebook / Google Colab**

---

## 📁 Project Structure

```text
Customer-Conversion-Prediction/
│
├── Customer_Conversion.ipynb
├── README.md
│
└── data/
    ├── train.csv
    ├── public_test.csv
    └── private_test.csv
```

---

## 🚀 Future Improvements

Potential improvements include:

* Hyperparameter tuning
* Cross-validation
* Feature importance analysis
* SHAP-based model explainability
* ROC-AUC and Precision-Recall curve analysis
* Probability calibration
* Model comparison using cross-validation
* Deployment as an interactive prediction application

---

## 👩‍💻 Author

**Prachi Mittal**
