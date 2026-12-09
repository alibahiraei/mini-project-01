# Credit Card Fraud Detection Project

## Project Overview

The goal of this project is to classify credit card transactions as legitimate or fraudulent using machine learning models.

---

# Phase 1: Exploratory Data Analysis (EDA) and Data Preparation

## 1. Load the Dataset

**Objective:** Load the dataset and store it in a Pandas DataFrame.



### Key Concepts

- `read_csv()`: Reads a CSV file.
- `DataFrame`: A two-dimensional tabular data structure.
- `df`: A variable that stores the dataset.

---

## 2. Analyze Dataset Structure

**Objective:** Understand the dimensions, columns, and data types of the dataset.



### Results

- Number of Samples: 284,807
- Number of Columns: 31
- Number of Features: 30
- Target Column: `Class`
- Memory Usage: 67.4 MB

### Key Concepts

- **Samples:** Individual observations or transactions.
- **Features:** Input variables used by a machine learning model.
- **Target:** The variable that the model tries to predict.
- **Data Types:** The types of values stored in each column.

### Important Notes

- `Class` is the target variable.
- The other 30 columns are input features.
- 30 columns have the `float64` data type.
- The `Class` column has the `int64` data type.

---

## 3. Descriptive Statistics

**Objective:** Calculate descriptive statistics to understand the distribution and characteristics of numerical features.



### Important Statistical Measures

| Measure | Description |
|---|---|
| count | Number of non-missing values |
| mean | Average value |
| std | Standard deviation |
| min | Minimum value |
| 25% | First quartile (Q1) |
| 50% | Median (Q2) |
| 75% | Third quartile (Q3) |
| max | Maximum value |

### Observations

- The mean of `Amount` is approximately 88.35.
- The median of `Amount` is 22.00.
- The maximum `Amount` is 25,691.16.
- The means of features V1 to V28 are approximately zero.
- The mean of `Class` is approximately 0.001727.

### Important Note

The mean of a binary target variable (0 and 1) represents the proportion of positive samples.

```text
0.001727 × 100 = 0.1727%
```

Approximately 0.17% of all transactions are fraudulent.

---

## 4. Check Missing Values

**Objective:** Identify missing values in the dataset.



### Key Concepts

- `isnull()`: Identifies missing values.
- `sum()`: Counts missing values in each column.
- `sum().sum()`: Calculates the total number of missing values in the entire dataset.

### Result

```text
Total Missing Values: 0
```

### Conclusion

There are no missing values in the dataset. Therefore, missing-value imputation or removal is not necessary at this stage.

---

## 5. Analyze Class Distribution

**Objective:** Examine the number and percentage of samples in each target class.



### Target Classes

- Class 0: Legitimate transactions.
- Class 1: Fraudulent transactions.

### Key Concepts

- `value_counts()`: Counts the occurrences of each class.
- `normalize=True`: Returns the relative frequency of each class.
- Multiplying by 100 converts proportions into percentages.

### Class Distribution and Class Imbalance

The dataset contains 284,807 transactions.

- Normal transactions (Class 0): 284,315 (99.827%)
- Fraudulent transactions (Class 1): 492 (0.173%)

**Class imbalance** occurs when one class has significantly more samples than another class.

This dataset is highly imbalanced because fraudulent transactions represent only 0.173% of all transactions.

### Why Is This Important?

A model could predict every transaction as normal and still achieve approximately 99.83% accuracy. However, it would fail to detect fraudulent transactions.

Therefore, Accuracy alone is not a reliable evaluation metric for this project. We should also evaluate Precision, Recall, and F1-score.

### Conclusion

Class imbalance is an important challenge in credit card fraud detection.

---

## 6. Separate Features and Target, and Split the Dataset

**Objective:** Separate the input features from the target column and create training and test datasets while preserving the class distribution.



### Notes

- `X` contains the 30 input features.
- `y` contains the target variable, `Class`.
- `stratify=y` preserves the class proportions in the training and test sets.
- `random_state=42` makes the split reproducible.

**Important:** Keep the split ratio consistent in `data_prep.py` and `train.py`. The reported test results contain 56,962 samples, which corresponds to a 20% test split of this dataset (`test_size=0.2`).

---

## 7. EDA Summary

During the Exploratory Data Analysis stage, we performed the following tasks:

1. Loaded the dataset using Pandas.
2. Analyzed the dataset structure and dimensions.
3. Generated descriptive statistics.
4. Checked for missing values.
5. Analyzed the target class distribution.
6. Separated features and target and prepared the train/test split.

### Dataset Overview

| Property | Value |
|---|---:|
| Number of Samples | 284,807 |
| Number of Features | 30 |
| Number of Columns | 31 |
| Target Variable | `Class` |
| Missing Values | 0 |
| Memory Usage | 67.4 MB |

### Final Conclusion

The dataset contains 284,807 transactions and 30 input features. There are no missing values, but the target classes are highly imbalanced. Understanding these characteristics is essential before proceeding to model training.

---

# Phase 2: Model Training and Initial Evaluation

## 8. Objective

The objective of this phase is to implement and train three machine learning models for credit card fraud detection.

## 9. Models

### Model 1: Logistic Regression

**Purpose:**

- Establish a baseline classification model.
- Analyze the performance of a linear classifier on an imbalanced dataset.

### Model 2: K-Nearest Neighbors (KNN)

**Purpose:**

- Analyze distance-based learning.
- Study the impact of feature scaling on model performance.

### Model 3: Decision Tree Classifier

**Purpose:**

- Explore nonlinear decision boundaries.
- Analyze overfitting behavior.
- Investigate the impact of class imbalance.



## 10. Training Strategy

All three models are trained using the training dataset. The test dataset is kept separate for evaluation.



## 11. Evaluation Metrics

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

**Important:** Because the dataset is highly imbalanced, Precision, Recall, F1-score, and the confusion matrix are especially important. Accuracy should not be considered alone.



### Initial Model Evaluation Results

| Model | Precision | Recall | F1-score | Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | [.826] | [.632] | [.716] | [.999] |
| KNN | [.918] | [.806] | [.858] | [.999] |
| Decision Tree | [.752] | [.744] | [.748] | [.999] |

---

# Phase 3: Cross-Validation

## 12. 5-Fold Stratified Cross-Validation

We used 5-Fold Stratified Cross-Validation to evaluate the three models. The evaluation was performed on the training dataset using Precision, Recall, and F1-score.

Stratification helps preserve the class distribution in each fold. In each round, four folds are used for training and one fold is used for validation.



### Results

The following table shows the mean score across the five folds.

| Model | Mean Precision | Mean Recall | Mean F1-score |
|---|---:|---:|---:|
| Logistic Regression | 0.876 | 0.629 | 0.731 |
| KNN | 0.932 | 0.753 | 0.833 |
| Decision Tree | 0.775 | 0.768 | 0.771 |

### Observation

KNN achieved the highest mean Precision and F1-score among the three models. Decision Tree achieved a slightly higher mean Recall than KNN.

---

# Phase 4: Mandatory Experiments

## 13. Experiment 1: Effect of Scaling

**Objective:** Investigate how feature scaling affects KNN performance.

We trained and evaluated KNN under two conditions:

- Without feature scaling.
- With `StandardScaler`.

Both models used the same training and test datasets and the same number of neighbors (`k=5`).



### Results

| Model | Scaling | Precision | Recall | F1-score |
|---|---|---:|---:|---:|
| KNN | Without Scaling | 1.000 | 0.030 | 0.059 |
| KNN | With Scaling | 0.918 | 0.806 | 0.858 |

### Why Is KNN Sensitive to Scaling?

KNN is a distance-based algorithm. Features with larger numerical ranges can dominate distance calculations. Scaling prevents features with larger ranges from having an unfair influence on the distance.

### Why Is Decision Tree Less Sensitive?

Decision Trees use feature thresholds to split data. They mainly depend on the order of feature values rather than their numerical scales. Therefore, feature scaling usually has little effect on their performance.

---

## 14. Experiment 2: Hyperparameter Tuning

**Objective:** Investigate how changing the selected hyperparameter affects model performance.

**Parameter being tested:** [2,5,10,None].
model=dicission tree

### Code

```python
for i in [2,5,10,None]:
    tree_model_deep=DecisionTreeClassifier(max_depth=i,random_state=42)
    tree_model_deep.fit(X_train,y_train)
    y_pred_deep=tree_model_deep.predict(X_test)
    print(f"\n===== Parameter Value {i} =====")
    print("Precision:", precision_score(y_test, y_pred_deep))
    print("Recall:", recall_score(y_test, y_pred_deep))
    print("F1-score:", f1_score(y_test, y_pred_deep))
```

### Results

| Parameter Value | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 2 | 0.765 | 0.7653 | 0.765 |
| 5 | 0.894 | 0.775 | 0.830 |
| 10 | 0.890 | 0.744 | 0.811 |
| None | 0.752 | 0.744 | 0.748 |

### Analysis

**Did overfitting occur?**

The experiment notes indicate possible overfitting when the parameter value was `None`. 

**Which value provides the best balance?**

Among the tested values, 5 achieved the highest F1-score (0.830) and the strongest reported balance between Precision and Recall.

---

## 15. Experiment 3: Impact of Classification Threshold

**Objective:** Investigate how different classification thresholds affect fraud detection performance.

**Model tested in the recorded experiment:** Logistic Regression.

We tested three thresholds: 0.3, 0.5, and 0.7.

### Code

```python
models = {
    "Logistic Regression": logistic_model,
    "KNN": knn_model,
    "Decision Tree": tree_model
}
Threshold=[0.3,0.5,0.7]

for model_name,model in models.items():
    y_proba=model.predict_proba(X_test)[:,1]
    print(f"\n===== {model_name} =====")
    for threshold in Threshold:
        y_pred=(y_proba>=threshold).astype(int)
        precision=precision_score(y_test,y_pred,zero_division=0)
        pricision=precision_score(y_test,y_pred,zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        tp, fp, fn, tn = confusion_matrix(
            y_test, y_pred, labels=[0, 1]).ravel()

        print(f"\nThreshold: {threshold}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-score: {f1:.4f}")
        print(f"False Positives: {fp}")
        print(f"False Negatives: {fn}")
```

### Results

| Threshold | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 0.3 | 0.7312 | 0.6939 | 0.7120 |
| 0.5 | 0.8267 | 0.6327 | 0.7168 |
| 0.7 | 0.8310 | 0.6020 | 0.6982 |

### Analysis

**1. What happens to Recall when the threshold decreases?**

When the threshold decreased from 0.5 to 0.3, Recall increased from 0.6327 to 0.6939. A lower threshold classifies more transactions as fraud, which can help detect more fraudulent cases.

**2. What happens to Precision?**

When the threshold decreased from 0.5 to 0.3, Precision decreased from 0.8267 to 0.7312. More legitimate transactions may be incorrectly classified as fraud, increasing False Positives.

**3. Which threshold would you recommend for a fraud detection system?**

For the recorded Logistic Regression experiment, threshold 0.5 achieved the highest F1-score (0.7168). Threshold 0.3 achieved higher Recall, so the preferred value depends on the relative cost of missed fraud and false alarms.

**4. What trade-off does the chosen threshold create?**

A lower threshold can detect more fraudulent transactions but may increase False Positives. A higher threshold may reduce false alarms but can miss more fraudulent transactions.

---

# Phase 5: Final Model Selection

## 16. Selected Model

After evaluating the three classification models, K-Nearest Neighbors (KNN) was selected as the final model.

KNN achieved the highest mean Precision and mean F1-score in the recorded 5-Fold Cross-Validation results. It also achieved strong test-set results and produced a low number of False Positives.

## 17. Selected Classification Threshold

**Current threshold: 0.5 (initial operating point).**

The threshold of 0.5 is retained as the initial operating point for the KNN model. However, the threshold experiment recorded in Phase 4 was performed with Logistic Regression. Therefore, the threshold results for Logistic Regression do not prove that 0.5 is the best threshold for KNN. A separate threshold comparison for KNN is needed to confirm the final value.

## 18. KNN Test Evaluation Results

The KNN model achieved the following results on the test dataset:

| Metric | Value |
|---|---:|
| Precision | 0.9186 |
| Recall | 0.8061 |
| F1-score | 0.8587 |
| Accuracy | 0.9995 |

### Confusion Matrix

| Actual / Predicted | Legitimate (0) | Fraud (1) |
|---|---:|---:|
| Legitimate (0) | 56,857 (TN) | 7 (FP) |
| Fraud (1) | 19 (FN) | 79 (TP) |

The model correctly detected 79 fraudulent transactions and incorrectly classified 7 legitimate transactions as fraudulent. However, it missed 19 fraudulent transactions.

## 19. Cross-Validation Results for KNN

The KNN mean scores across the five stratified folds were:

- Mean Precision: 0.932
- Mean Recall: 0.753
- Mean F1-score: 0.833

Cross-validation evaluates the model on multiple training/validation splits and provides a broader view of its performance than a single split.

## 20. Class Imbalance

The dataset is highly imbalanced. Fraudulent transactions represent approximately 0.17% of the entire dataset.

Therefore, Accuracy alone is not a reliable measure of model performance. Precision, Recall, F1-score, and the Confusion Matrix are more informative for evaluating fraud detection.

## 21. Overfitting Behavior

Cross-validation was used to evaluate the model across different data splits. KNN achieved a mean F1-score of 0.833 across the five folds and a test F1-score of 0.8587.

These results are encouraging. However, training scores and fold-by-fold score variation have not been included here, so overfitting cannot be ruled out conclusively from these results alone.

## 22. False Positive / False Negative Trade-off

The KNN model produced:

- 7 False Positives: legitimate transactions incorrectly flagged as fraud.
- 19 False Negatives: fraudulent transactions incorrectly classified as legitimate.

A low number of False Positives reduces unnecessary fraud alerts and manual investigations. However, False Negatives represent fraudulent transactions that the model failed to detect. For a fraud detection system, missing fraudulent transactions can be costly. Therefore, improving Recall while keeping False Positives at an acceptable level is important.

## 23. Final Decision

KNN was selected as the final model because it achieved the highest mean Precision and F1-score in the recorded cross-validation comparison, strong test-set Precision and Recall, and only 7 False Positives.

The threshold of 0.5 is currently used as an initial operating point. It should be confirmed by evaluating different thresholds specifically for KNN and considering the costs of False Positives and False Negatives.

---

# Phase 6: Model Saving and JSON Prediction

## 24. Save the Final Model and Scaler

**Objective:** Save the trained KNN model and its fitted StandardScaler so that they can be loaded later without retraining.



### Saved Files

- `models/model.pkl`: Trained KNN estimator.
- `models/scal.pkl`: Fitted StandardScaler.

## 25. JSON Input and Prediction Script

**Objective:** Load the saved model and scaler, receive a transaction in JSON format, perform prediction, and return a JSON result.

### Input Example

The input JSON must contain all 30 features required by the model: `Time`, `V1` through `V28`, and `Amount`. It must not contain the target column `Class`.

```text
[Insert the complete, valid input.json example here.]
```

### Prediction Code

```python
# Paste the final, tested code from src/predict.py here.
```

### Output Example

```text
[Insert the actual JSON prediction output here.]
```

---

# Appendix A: Important Terminology

| English Term | Meaning |
|---|---|
| Exploratory Data Analysis (EDA) | Exploratory analysis of data |
| Dataset | Collection of data |
| Sample | Individual observation |
| Feature | Input variable |
| Target Variable | Output variable to predict |
| DataFrame | Tabular data structure in Pandas |
| Descriptive Statistics | Summary statistics |
| Mean | Average |
| Median | Middle value |
| Standard Deviation | Measure of data dispersion |
| Missing Value | Missing data |
| Class Distribution | Distribution of target classes |
| Class Imbalance | Unequal class distribution |
| Fraudulent Transaction | Fraudulent transaction |
| Legitimate Transaction | Valid transaction |
| Data Preprocessing | Data preparation before modeling |
| Model Evaluation | Measuring model performance |
| Cross-Validation | Evaluating a model across multiple data splits |
| Precision | Proportion of predicted fraud cases that are actually fraud |
| Recall | Proportion of actual fraud cases correctly detected |
| F1-score | Harmonic mean of Precision and Recall |
| False Positive | Legitimate transaction incorrectly predicted as fraud |
| False Negative | Fraudulent transaction incorrectly predicted as legitimate |
| Classification Threshold | Probability cut-off used to assign a class |

---

# Appendix B: Project Code Files

| File | Responsibility |
|---|---|
| `src/data_prep.py` | Load and inspect the dataset; examine class distribution and prepare the data split |
| `src/train.py` | Train the final KNN model and save the model and scaler |
| `src/experiments.py` (if created) | Run model comparisons, cross-validation, scaling, hyperparameter, and threshold experiments |
| `src/predict.py` | Load saved artifacts, receive JSON input, and return a prediction in JSON format |
