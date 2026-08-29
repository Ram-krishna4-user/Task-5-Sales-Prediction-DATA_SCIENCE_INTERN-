

##  Project Overview

This project focuses on **predicting product sales using machine learning** based on advertising expenditure across different media channels.

The dataset contains advertising spending information for:

*  **TV**
*  **Radio**
*  **Newspaper**

The target variable is:

*  **Sales**

The project was completed as part of the **Data Science Internship at OASIS INFOBYTE – Task 5: Sales Prediction Using Python**.

The main objective is to understand the relationship between advertising expenditure and sales and build regression models capable of predicting future sales.

---

##  Objective

The primary objectives of this project are:

1. Analyze the relationship between advertising expenditure and product sales.
2. Perform Exploratory Data Analysis (EDA).
3. Identify the advertising channel most strongly associated with sales.
4. Prepare features and target variables for machine learning.
5. Train regression models for sales prediction.
6. Evaluate and compare different regression algorithms.
7. Identify the most important features influencing sales.

---

##  Dataset

The project uses an advertising dataset containing **200 observations**.

### Dataset Features

| Feature     | Description                               |
| ----------- | ----------------------------------------- |
| `Sl. No.`   | Serial number of the observation          |
| `TV`        | Advertising expenditure through TV        |
| `Radio`     | Advertising expenditure through Radio     |
| `Newspaper` | Advertising expenditure through Newspaper |
| `Sales`     | Product sales / target variable           |

### Dataset Shape

```text
Rows    : 200
Columns : 5
```

There are no missing values in the dataset.

---

##  Technologies & Libraries

The project was developed using Python and the following libraries:

* **Python**
* **Pandas** – Data manipulation and analysis
* **NumPy** – Numerical computations
* **Matplotlib** – Data visualization
* **Seaborn** – Statistical visualization
* **Scikit-learn** – Machine learning and model evaluation
* **Jupyter Notebook / Google Colab** – Development environment

---

##  Project Workflow

```text
Dataset
   ↓
Data Loading
   ↓
Data Exploration
   ↓
Exploratory Data Analysis
   ↓
Pairplot & Scatterplots
   ↓
Correlation Analysis
   ↓
Feature & Target Selection
   ↓
Train-Test Split
   ↓
Model Training
   ├── Linear Regression
   └── Random Forest Regression
   ↓
Model Evaluation
   ↓
Model Comparison
   ↓
Feature Importance Analysis
   ↓
Sales Prediction
```

---

#  Exploratory Data Analysis

## 1. Data Loading

The dataset was loaded using Pandas.

```python
import pandas as pd

df = pd.read_csv("Advertising_5.csv")
```

Initial records were inspected using:

```python
df.head()
df.tail()
```

---

## 2. Basic EDA

The following operations were performed to understand the dataset:

```python
df.shape
df.dtypes
df.columns
df.info()
df.describe()
df.isnull().sum()
```

### Key Findings

* The dataset contains **200 records**.
* There are **5 columns**.
* The numerical features are suitable for regression modeling.
* No missing values were found.
* The target variable is `Sales`.

---

#  Data Visualization

## Pairplot

A Seaborn pairplot was used to visualize relationships between the numerical variables.

```python
sns.pairplot(df)
plt.show()
```

The pairplot helps identify relationships, distributions, and possible correlations between advertising channels and sales.

---

## Scatterplots

Individual scatterplots were created for:

### TV vs Sales

```python
sns.scatterplot(x='TV', y='Sales', data=df)
```

### Radio vs Sales

```python
sns.scatterplot(x='Radio', y='Sales', data=df)
```

### Newspaper vs Sales

```python
sns.scatterplot(x='Newspaper', y='Sales', data=df)
```

These visualizations help understand how sales change with advertising expenditure across each medium.

---

#  Correlation Analysis

A correlation heatmap was created to understand relationships between the variables.

```python
plt.figure(figsize=(6,5))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.show()
```

### Observation

Based on the analysis:

* **TV** has the highest correlation with Sales.
* **Radio** has a moderate relationship with Sales.
* **Newspaper** has the lowest relationship with Sales.

This suggests that TV advertising expenditure is particularly useful for predicting sales in this dataset.

---

#  Feature & Target Selection

The target variable is:

```text
Sales
```

The remaining columns were used as input features.

```python
X = df.drop("Sales", axis=1)
y = df["Sales"]
```

### Features

```text
Sl. No.
TV
Radio
Newspaper
```

### Target

```text
Sales
```

---

#  Train-Test Split

The dataset was divided into training and testing sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### Split

| Dataset       | Percentage |
| ------------- | ---------: |
| Training Data |        80% |
| Testing Data  |        20% |

The `random_state=42` ensures reproducibility.

---

#  Machine Learning Models

Two regression algorithms were implemented and compared.

## 1. Linear Regression

Linear Regression was used as the baseline regression model.

```python
from sklearn.linear_model import LinearRegression

lr = LinearRegression()

lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)
```

---

## 2. Random Forest Regression

Random Forest Regression was used as a non-linear ensemble model.

```python
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(
    random_state=42
)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)
```

---

#  Model Evaluation

The models were evaluated using three standard regression metrics:

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted values.

**Lower is better.**

### Root Mean Squared Error (RMSE)

Measures the square root of the average squared prediction error.

**Lower is better.**

### R² Score

Measures how well the model explains the variance in the target variable.

**Higher is better.**

---

#  Model Performance

Using the provided dataset and the same train-test split (`test_size=0.2`, `random_state=42`), the models achieved:

| Model             |        MAE |       RMSE |   R² Score |
| ----------------- | ---------: | ---------: | ---------: |
| Linear Regression |     1.4651 |     1.7886 |     0.8986 |
| **Random Forest** | **0.6698** | **0.8227** | **0.9786** |

###  Best Performing Model

**Random Forest Regression** achieved the best overall performance.

It produced:

* Lowest MAE
* Lowest RMSE
* Highest R² Score

Therefore, Random Forest is the stronger model among the two tested for this dataset.

---

#  Feature Importance

Feature importance was extracted from the Random Forest model.

```python
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance.sort_values(
    by="Importance",
    ascending=False
)
```

### Feature Importance Results

| Feature   | Importance |
| --------- | ---------: |
| TV        |     0.6222 |
| Radio     |     0.3600 |
| Newspaper |     0.0122 |
| Sl. No.   |     0.0056 |

### Key Insight

**TV advertising** is the most influential feature in the trained Random Forest model, followed by **Radio**.

Newspaper advertising contributes comparatively little to the model's predictive performance.

> Note: `Sl. No.` is an identifier rather than a meaningful predictive feature. For a production-quality model, it would be better to exclude it before training.

---

#  Key Insights

From the complete analysis:

1.  **TV advertising has the strongest relationship with Sales.**
2.  **Radio advertising also contributes significantly to sales prediction.**
3.  **Newspaper advertising has comparatively low predictive importance.**
4.  Random Forest performed substantially better than Linear Regression on the test set.
5.  The Random Forest model achieved an R² score of approximately **0.9786**.
6.  Advertising expenditure can be used to build an effective sales prediction model for this dataset.
7.  Feature importance confirms that TV and Radio are the dominant predictors.

---

#  What I Learned

Through this project, I gained practical experience in:

* Data loading and preprocessing
* Exploratory Data Analysis
* Data visualization
* Correlation analysis
* Feature and target selection
* Train-test splitting
* Regression algorithms
* Linear Regression
* Random Forest Regression
* Model evaluation
* MAE, RMSE and R² metrics
* Feature importance
* Comparing machine learning models
* Interpreting machine learning results

---

#  Project Structure

```text
Sales-Prediction-Using-Python/
│
├──  Advertising_5.csv
├──  OASISI_INFOBYTE_task_5.ipynb
├──  README.md
```

---

#  How to Run the Project

## 1. Clone the Repository

```bash
git clone https://github.com/your-username/Sales-Prediction-Using-Python.git
```

## 2. Navigate to the Project

```bash
cd Sales-Prediction-Using-Python
```

## 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## 4. Start Jupyter Notebook

```bash
jupyter notebook
```

## 5. Open the Notebook

Open:

```text
OASISI_INFOBYTE_task_5.ipynb
```

## 6. Run All Cells

Make sure `Advertising_5.csv` is available in the same project directory.

---

#  Google Colab

The original notebook was developed using **Google Colab** and includes a file-upload workflow.

You can also upload the notebook to Google Colab and execute the cells there.

---

#  Future Improvements

The project can be improved further by:

* Removing the `Sl. No.` identifier from the features.
* Performing systematic feature selection.
* Applying cross-validation.
* Hyperparameter tuning for Random Forest.
* Testing additional regression algorithms.
* Comparing Gradient Boosting, XGBoost and other ensemble models.
* Creating a prediction interface using Flask or Streamlit.
* Saving the trained model using `joblib` or `pickle`.
* Building an interactive dashboard for advertising and sales analysis.
* Deploying the final model as a web application.

---

#  Important Note

This project demonstrates machine learning using a relatively small dataset of 200 observations.

Therefore, the reported performance should not automatically be interpreted as real-world business performance. Additional validation, larger datasets, and appropriate feature engineering would be required before deploying such a model in a production environment.

---

# Author

**RAMKRISHNA GHOSH**

 Computer Science & Engineering
 Data Science & Machine Learning Enthusiast
 M.Tech in Data Science

### Areas of Interest

* Data Science
* Machine Learning
* Artificial Intelligence
* Computer Vision
* Deep Learning
* Python
* Research & Development

---

#  Internship

This project was completed as part of:

**OASIS INFOBYTE – Data Science Internship**

### Task

**Task 5 – Sales Prediction Using Python**

---

##  If you found this project useful

Consider giving the repository a  **star** and checking out my other Data Science and Machine Learning projects.

**Thank you for visiting! **
