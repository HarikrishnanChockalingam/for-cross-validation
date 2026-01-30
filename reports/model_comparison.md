# Model Comparison Report

## Random Forest Hyperparameter Tuning
**Best Parameters:**
```json
{'classifier__max_depth': 20, 'classifier__min_samples_leaf': 2, 'classifier__n_estimators': 50}
```

## Cross-Validation Results

                             Model  Accuracy  Precision   Recall  F1 Score
            Decision Tree (K-Fold)  0.817575   0.616273 0.629647  0.622839
        Decision Tree (Stratified)  0.815159   0.610035 0.631214  0.620418
                      SVM (K-Fold)  0.851685   0.741902 0.583161  0.652962
                  SVM (Stratified)  0.851562   0.741314 0.583382  0.652881
    Random Forest (Tuned) (K-Fold)  0.863478   0.784677 0.591997  0.674778
Random Forest (Tuned) (Stratified)  0.863580   0.787112 0.589629  0.674084

## Visualizations

![confusion_matrix_decision_tree.png](figures/confusion_matrix_decision_tree.png)

![confusion_matrix_svm_(linear).png](figures/confusion_matrix_svm_(linear).png)

![confusion_matrix_random_forest.png](figures/confusion_matrix_random_forest.png)

![roc_curve_comparison.png](figures/roc_curve_comparison.png)

![feature_importance.png](figures/feature_importance.png)



## Observations
- **Stratified K-Fold** maintains the percentage of samples for each class, which is crucial for imbalanced datasets like Adult Income (<25% >50K).
- **Random Forest** generally outperforms a single Decision Tree due to bagging, reducing variance.
- **SVM** with a linear kernel provides a strong baseline for high-dimensional data after one-hot encoding.
- **ROC Curves** show the trade-off between TPR and FPR; Random Forest typically covers more area (higher AUC).
- **Confusion Matrix** reveals specific misclassifications, helping understand if models are biased towards the majority class.
