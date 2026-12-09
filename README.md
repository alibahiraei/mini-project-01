# Credit Card Fraud Detection



# 1. Problem Description

## Business Scenario

Credit card fraud is a major challenge for banks and financial institutions.

Fraudulent transactions can cause financial losses for customers and banks. Therefore, financial institutions need automated systems to identify suspicious transactions.

This project uses machine learning to classify credit card transactions as legitimate or fraudulent.

## Objective

The main objective is to build a machine learning model that can detect fraudulent transactions while minimizing false alarms.

The project focuses on comparing different classification algorithms, evaluating their performance, and selecting the most suitable model.

## Dataset

The dataset was obtained from Kaggle:

[Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Dataset characteristics:

- Total transactions: 284,807
- Total columns: 31
- Input features: 30
- Target variable: `Class`
- Class 0: Legitimate transactions
- Class 1: Fraudulent transactions

# 2. Data Analysis

## Dataset Statistics

The initial data analysis produced the following results:

| Property | Value |
|---|---:|
| Total Samples | 284,807 |
| Total Columns | 31 |
| Input Features | 30 |
| Missing Values | 0 |
| Memory Usage | 67.4 MB |
| Mean Transaction Amount | 88.35 |
| Median Transaction Amount | 22.00 |
| Maximum Transaction Amount | 25,691.16 |

## Feature Information

The dataset contains 30 input features:

- `Time`: Time information of the transaction.
- `V1` to `V28`: Anonymized numerical features.
- `Amount`: Transaction amount.
- `Class`: Target variable.

The target variable contains two classes:

- 0: Legitimate transaction.
- 1: Fraudulent transaction.

## Missing Value Analysis

The dataset was checked for missing values.

**Result:**

Total Missing Values: 0

No missing-value imputation or removal was required.

## Class Imbalance

The dataset is highly imbalanced.

| Class | Transactions | Percentage |
|---|---:|---:|
| Legitimate (0) | 284,315 | 99.827% |
| Fraud (1) | 492 | 0.173% |

Because fraudulent transactions represent only a very small percentage of the dataset, Accuracy alone is not a reliable evaluation metric.

Precision, Recall, F1-score, and the Confusion Matrix are also important.

## Train-Test Split

The dataset was divided into:

- 80% Training data.
- 20% Testing data.

Stratified sampling was used to preserve the class distribution in both datasets.

The random state was set to 42.

# 3. Initial Hypothesis

Before training the models, the following hypotheses were considered:

**1. Logistic Regression**

Logistic Regression was expected to provide a baseline classification model. Its performance might be limited by the complex patterns in fraudulent transactions.

**2. K-Nearest Neighbors (KNN)**

KNN was expected to be sensitive to feature scaling because it uses distance calculations.

Feature scaling was expected to improve its performance significantly.

**3. Decision Tree**

Decision Tree was expected to identify nonlinear patterns in the data.

However, an unrestricted Decision Tree was expected to have a risk of overfitting.

**4. Evaluation Metrics**

Because of the highly imbalanced dataset, Recall and Precision were expected to be more informative than Accuracy alone.

# 4. Model Comparison

## Implemented Models

Three classification models were implemented:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree Classifier

## Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Fraud Precision and Fraud Recall were particularly important because the main objective was detecting fraudulent transactions.

## 5-Fold Stratified Cross-Validation

Five-Fold Stratified Cross-Validation was performed on the training dataset.

Stratification was used to preserve the class distribution across all five folds.

The mean results were:

| Model | Mean Precision | Mean Recall | Mean F1-score |
|---|---:|---:|---:|
| Logistic Regression | 0.876 | 0.629 | 0.731 |
| KNN | 0.932 | 0.753 | 0.833 |
| Decision Tree | 0.775 | 0.768 | 0.771 |

KNN achieved the highest mean Precision and F1-score among the three models.



# 5. Scaling Experiment

## Objective

The goal of this experiment was to investigate how feature scaling affects KNN performance.

Two KNN models were evaluated:

- KNN without feature scaling.
- KNN with StandardScaler.

Both models used the same training and testing datasets and the same number of neighbors (`k=5`).

## Results

| Model | Scaling | Precision | Recall | F1-score |
|---|---|---:|---:|---:|
| KNN | Without Scaling | 1.000 | 0.030 | 0.059 |
| KNN | With Scaling | 0.918 | 0.806 | 0.858 |

## Analysis

KNN is a distance-based algorithm. Features with larger numerical ranges can dominate distance calculations.

Feature scaling helps prevent this problem by putting features on comparable scales.

The experiment showed a significant improvement in Recall and F1-score after applying StandardScaler.

Decision Trees are less sensitive to scaling because they use feature thresholds to split data and mainly depend on the order of feature values.

# 6. Hyperparameter Experiment

## Objective

The purpose of this experiment was to investigate how changing a model hyperparameter affects classification performance.

**Parameter Tested:** [decision tree]

## Results

| Parameter Value | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 2 | 0.765 | 0.7653 | 0.765 |
| 5 | 0.894 | 0.775 | 0.830 |
| 10 | 0.890 | 0.744 | 0.811 |
| None | 0.752 | 0.744 | 0.748 |

## Analysis

The recorded experiment indicated possible overfitting with the decision treee parameter setting.

Parameter value 5 provided the best balance between Precision and Recall, with the highest F1-score of 0.830.

# 7. Final Model Selection

## Selected Model

K-Nearest Neighbors (KNN) was selected as the final model.

The main reasons were:

- Highest mean Precision in Cross-Validation.
- Highest mean F1-score in Cross-Validation.
- Strong performance on the test dataset.
- Low number of False Positives.

## Selected Classification Threshold

The initial classification threshold was set to 0.5.

The effect of different thresholds should also be considered before deploying the model.

## Final KNN Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.9995 |
| Precision | 0.9186 |
| Recall | 0.8061 |
| F1-score | 0.8587 |

## Confusion Matrix

| Actual / Predicted | Legitimate (0) | Fraud (1) |
|---|---:|---:|
| Legitimate (0) | 56,857 (TN) | 7 (FP) |
| Fraud (1) | 19 (FN) | 79 (TP) |

The model correctly identified 79 fraudulent transactions and incorrectly classified 7 legitimate transactions as fraudulent.

However, it missed 19 fraudulent transactions.

## Final Decision

KNN was selected because it achieved strong Precision, Recall, and F1-score while producing a low number of False Positives.

The model provides a reasonable balance between detecting fraud and minimizing unnecessary fraud alerts.

When the threshold is set to 0.3, the False Negative (FN) value decreases to 15. Since the main goal is to detect fraudulent transactions, the model performs better at this threshold

# 8. Running Instructions

## Requirements

The project requires:

- Python
- Pandas
- Scikit-learn
- Joblib

## Installation

Clone the repository:

```bash
git clone https://github.com/alibahiraei/mini-project-01.git
```

Navigate to the project directory:

```bash
cd mini-project-01
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Training

To train the final KNN model and save the trained model and scaler, run:

```bash
python src/train.py
```

The trained files will be saved in the `models` directory:

- `model.pkl`
- `scal.pkl`

## Prediction

Provide a transaction in JSON format using `input.json`.

Then run:

```bash
python src/predict.py
```

The script loads the trained model and scaler, processes the input transaction, and returns a JSON prediction.

Example output:

```json
{
    "prediction": "Legitimate",
    "class_id": 0,
    "probability": 0.0,
    "threshold": 0.5,
    "status": "success"
}
```

# 9. Reflection

### Question 1: Why is Accuracy a misleading metric for this dataset?

Accuracy is misleading because the dataset is highly imbalanced. Most transactions are legitimate, while only a very small percentage are fraudulent. Therefore, a model can achieve very high accuracy even if it fails to detect many fraudulent transactions. Precision, Recall, and F1-score provide a better evaluation.

### Question 2: What is the trade-off between detecting more fraudulent transactions and generating more false alarms?

Detecting more fraudulent transactions usually requires lowering the classification threshold. This increases Recall but may decrease Precision because more legitimate transactions can be incorrectly classified as fraud. Therefore, the goal is to balance fraud detection with an acceptable number of false alarms.

### Question 3: If you had one additional week, what would you improve in your fraud detection system?

I would test additional classification algorithms, investigate techniques for handling class imbalance, and optimize the classification threshold. I would also focus on reducing False Negatives while maintaining an acceptable number of False Positives. Finally, I would evaluate the model on new and unseen transaction data.




## ==========================================================================================================================


.

## 3. Hypothesis Before Modeling
### 1. Which model do you expect to perform best for fraud detection? Why?
 I expect Logistic Regression to provide a strong baseline because the problem is binary classification. However, I expect the Decision Tree to capture nonlinear relationships that Logistic Regression may miss.
### 2. Which metric is more important for this problem: Precision, Recall, or F1-score? Why?
 I expect Recall to be particularly important because failing to detect a fraudulent transaction can have a significant cost. However, maximizing Recall alone may produce too many false alarms, so Precision and F1-score should also be considered.
### 3. What do you expect to happen if the model predicts all transactions as legitimate?
The model may achieve very high accuracy (about 99.83%), but it will fail to detect fraudulent transactions. Its recall for the fraud class will be zero.
### 4. Do you expect feature scaling to significantly affect KNN performance?
Yes. KNN is distance-based, so features with larger scales can dominate distance calculations. Feature scaling is expected to improve its performance.
### 5. Do you expect the Decision Tree to overfit? Why?
Yes. A Decision Tree can easily overfit, especially if it grows too deep. It may memorize the training data instead of learning general patterns, resulting in poor performance on unseen data.

## 4.  After Training Analysis

## 9. Reflection

### 1. Was your initial hypothesis correct?

Yes, most of my initial hypotheses were correct.

KNN was sensitive to feature scaling, and applying StandardScaler significantly improved its performance.

Decision Tree was also able to learn nonlinear patterns. The experiments suggested that an unrestricted model could overfit.

Logistic Regression provided a baseline, but KNN achieved better overall results.

### 2. Which model performed best?

K-Nearest Neighbors (KNN) performed best overall.

It achieved the highest mean Precision and F1-score in 5-Fold Stratified Cross-Validation.

On the test dataset, KNN achieved:

- Precision: 0.9186
- Recall: 0.8061
- F1-score: 0.8587
- Accuracy: 0.9995

It also produced only 7 False Positives.

### 3. Which metric was most informative?

Recall was particularly informative because the main objective was to detect fraudulent transactions.

However, Precision was also important because it helped measure the number of false fraud alerts.

F1-score provided a useful balance between Precision and Recall.

### 4. How did class imbalance affect the results?

The dataset was highly imbalanced.

Therefore, Accuracy alone was not sufficient for evaluating model performance.

Precision, Recall, F1-score, and the Confusion Matrix were essential for a more meaningful evaluation.

### 5. What was the trade-off between False Positives and False Negatives?

The selected KNN model produced:

- 7 False Positives
- 19 False Negatives

A low number of False Positives reduces unnecessary fraud alerts and manual investigations.

However, False Negatives represent fraudulent transactions that the model failed to detect.

The model achieved high Precision and a relatively low number of false alerts, but it still missed 19 fraudulent transactions.

This shows the trade-off between minimizing false alarms and detecting as many fraudulent transactions as possible.



