from sklearn.model_selection import cross_validate, StratifiedKFold, KFold
import pandas as pd
import numpy as np

def evaluate_model_cv(model, X, y, cv_strategy, model_name="Model"):
    """
    Evaluates a model using cross-validation and returns a summary dictionary.
    
    Args:
        model: The estimator or pipeline to evaluate.
        X: Features.
        y: Target.
        cv_strategy: Cross-validation object (KFold or StratifiedKFold).
        model_name: Name of the model for logging.
        
    Returns:
        dict: Average scores for Accuracy, Precision, Recall, F1.
    """
    print(f"Evaluating {model_name}...")
    
    # Metrics to calculate
    scoring = {
        'accuracy': 'accuracy',
        'precision': 'precision',
        'recall': 'recall',
        'f1': 'f1'
    }
    
    # Run Cross Validation
    scores = cross_validate(model, X, y, cv=cv_strategy, scoring=scoring, n_jobs=-1)
    
    # Calculate means
    results = {
        'Model': model_name,
        'Accuracy': np.mean(scores['test_accuracy']),
        'Precision': np.mean(scores['test_precision']),
        'Recall': np.mean(scores['test_recall']),
        'F1 Score': np.mean(scores['test_f1'])
    }
    
    return results

def print_results(results):
    print(f"--- Results for {results['Model']} ---")
    print(f"Accuracy:  {results['Accuracy']:.4f}")
    print(f"Precision: {results['Precision']:.4f}")
    print(f"Recall:    {results['Recall']:.4f}")
    print(f"F1 Score:  {results['F1 Score']:.4f}")
    print("-" * 30)
