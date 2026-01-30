import pandas as pd
import sys
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, KFold, GridSearchCV

# Ensure we can import from src
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from data_loader import load_data, get_preprocessor
from model_evaluation import evaluate_model_cv, print_results
from visualization import plot_confusion_matrix, plot_roc_curve, plot_feature_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def main():
    print("Starting Model Evaluation Project...")
    
    # 1. Load Data
    X, y = load_data()
    
    # 2. Preprocessing
    preprocessor = get_preprocessor(X)
    
    # 3. Define Models
    # Decision Tree
    dt_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', DecisionTreeClassifier(random_state=42))])
    
    # SVM (Linear kernel is usually faster for larger datasets)
    # Using 'linear' to keep runtime reasonable for 'adult' dataset (~30k samples).
    # If too slow, consider using LinearSVC or subsampling data.
    svm_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', LinearSVC(dual='auto', random_state=42))]) 
    
    # Random Forest (Base for Pipeline structure, tuning comes next)
    rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', RandomForestClassifier(random_state=42))])
    
    # 4. Hyperparameter Tuning for Random Forest
    print("\n--- Hyperparameter Tuning for Random Forest ---")
    param_grid = {
        'classifier__n_estimators': [50],
        'classifier__max_depth': [10, 20],
        'classifier__min_samples_leaf': [2]
    }
    
    # Using 3-fold for tuning to speed it up
    cv_tune = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(rf_pipeline, param_grid, cv=cv_tune, scoring='accuracy', n_jobs=-1, verbose=1)
    
    # To save time in demonstration, we can use a subset for tuning if dataset is huge,
    # but Adult is manageable (~1 minute on modern CPU).
    print("Tuning Random Forest... (This might take a minute)")
    grid_search.fit(X, y)
    
    best_rf_model = grid_search.best_estimator_
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best CV Accuracy (Tuning phase): {grid_search.best_score_:.4f}")
    
    # 5. Evaluation with Cross-Validation
    # We will evaluate 3 models: DT, SVM, Best RF
    models = {
        'Decision Tree': dt_pipeline,
        'SVM': svm_pipeline,
        'Random Forest (Tuned)': best_rf_model
    }
    
    # Define CV strategies
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    results = []
    
    print("\n--- Starting Detailed Model Evaluation ---")
    
    for name, model in models.items():
        # K-Fold
        print(f"\nEvaluating {name} using K-Fold...")
        res_kf = evaluate_model_cv(model, X, y, kf, model_name=f"{name} (K-Fold)")
        results.append(res_kf)
        print_results(res_kf)
        
        # Stratified K-Fold
        print(f"Evaluating {name} using Stratified K-Fold...")
        res_skf = evaluate_model_cv(model, X, y, skf, model_name=f"{name} (Stratified)")
        results.append(res_skf)
        print_results(res_skf)
        
    # 6. Visualization & Final Assessment on a Hold-out Set
    # CV gives us robust metrics, but for plots like ROC and Confusion Matrix, 
    # it's clearer to show on a single representative test set or aggregate.
    # We will split data once for visualization purposes.
    print("\n--- Generating Visualizations ---")
    X_train_vis, X_test_vis, y_train_vis, y_test_vis = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    figures_dir = 'reports/figures'
    os.makedirs(figures_dir, exist_ok=True)
    generated_figures = []
    
    # Train best models on this split for plotting
    plot_models = {
        'Decision Tree': dt_pipeline,
        'SVM (Linear)': svm_pipeline,
        'Random Forest': best_rf_model
    }
    
    for name, model in plot_models.items():
        model.fit(X_train_vis, y_train_vis)
        y_pred = model.predict(X_test_vis)
        
        # Confusion Matrix
        fig_cm = plot_confusion_matrix(y_test_vis, y_pred, name, figures_dir)
        generated_figures.append(fig_cm)
        
    # ROC Curve Comparison
    fig_roc = plot_roc_curve(plot_models, X_test_vis, y_test_vis, figures_dir)
    generated_figures.append(fig_roc)
    
    # Feature Importance (Random Forest only)
    # Need to access the classifier step and feature names
    # Best RF is a pipeline.
    rf_classifier = best_rf_model.named_steps['classifier']
    
    # Extract feature names from preprocessor
    # This is tricky with ColumnTransformer but possible
    try:
        preprocessor = best_rf_model.named_steps['preprocessor']
        
        # Get feature names from one-hot encoder
        ohe_feature_names = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out()
        num_feature_names = preprocessor.named_transformers_['num']['scaler'].get_feature_names_out()
        
        # In sklearn < 1.0 logic might differ, assuming typical setup
        # If numeric features were passed by name to ColumnTransformer, we rely on input DF
        # But get_preprocessor uses selector. Let's try to reconstruct or use generic names if fails.
        
        # Simpler approach: numeric cols + Encoded cols
        # We know numeric cols are first if we look at get_preprocessor
        # numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
        # categorical_features = X.select_dtypes(include=['object', 'category']).columns
        # But let's trust sklearn's get_feature_names_out if available (v1.0+)
        
        all_feature_names = list(num_feature_names) + list(ohe_feature_names)
        
        fig_feat = plot_feature_importance(rf_classifier, all_feature_names, figures_dir)
        if fig_feat:
            generated_figures.append(fig_feat)
    except Exception as e:
        print(f"Could not generate feature importance plot: {e}")
        
    # 7. Save Comparison Report
    save_report(results, grid_search.best_params_, generated_figures)

def save_report(results, best_rf_params, figures):
    df_results = pd.DataFrame(results)
    
    # Try to create markdown table, fallback to string if tabulate not installed
    try:
        table_str = df_results.to_markdown(index=False)
    except ImportError:
        table_str = df_results.to_string(index=False)
        
    figures_md = ""
    for fig in figures:
        # Markdown for image: ![Alt Text](path/to/image)
        # Relative path from report file
        figures_md += f"![{fig}](figures/{fig})\n\n"
    
    report_content = f"""# Model Comparison Report

## Random Forest Hyperparameter Tuning
**Best Parameters:**
```json
{best_rf_params}
```

## Cross-Validation Results

{table_str}

## Visualizations

{figures_md}

## Observations
- **Stratified K-Fold** maintains the percentage of samples for each class, which is crucial for imbalanced datasets like Adult Income (<25% >50K).
- **Random Forest** generally outperforms a single Decision Tree due to bagging, reducing variance.
- **SVM** with a linear kernel provides a strong baseline for high-dimensional data after one-hot encoding.
- **ROC Curves** show the trade-off between TPR and FPR; Random Forest typically covers more area (higher AUC).
- **Confusion Matrix** reveals specific misclassifications, helping understand if models are biased towards the majority class.
"""
    
    os.makedirs('reports', exist_ok=True)
    report_path = 'reports/model_comparison.md'
    with open(report_path, 'w') as f:
        f.write(report_content)
    
    print(f"\nReport saved to {os.path.abspath(report_path)}")

if __name__ == "__main__":
    main()
