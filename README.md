Academic Risk Assessment using Machine Learning
This project explores how supervised machine learning can be used to identify students who may be at academic risk. The goal is to classify students into risk categories (High, Medium, Low) using demographic and academic features.
The focus of the project is not just prediction, but proper evaluation, model comparison, and understanding which factors influence academic outcomes.

Dataset
Source: UCI Machine Learning Repository
Dataset: Student Performance (Mathematics subset)
395 student records
30 attributes
To prevent data leakage, intermediate grades (G1, G2) were removed.
The final grade (G3) was converted into three risk categories:

0–9 → High Risk
10–13 → Medium Risk
14–20 → Low Risk

Approach
Data preprocessing and one-hot encoding
Stratified train–test split
Model comparison using:
Logistic Regression
Decision Tree
Random Forest
Gradient Boosting
Evaluation using Macro F1-score and 5-fold cross-validation
Macro F1-score was chosen to ensure balanced evaluation across all risk classes.

Results
Ensemble models showed stronger generalization compared to single-tree models.
Feature analysis indicated that study time, prior failures, and absences were among the most influential predictors.

How to Run
1.python3 -m venv venv
2.source venv/bin/activate
3.python train.py
4.streamlit run app.py

What This Project Demonstrates
Understanding of supervised learning
Awareness of data leakage
Proper evaluation methodology
Model comparison and validation
Basic model interpretability