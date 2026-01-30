import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import pandas as pd
import numpy as np
import os

def plot_confusion_matrix(y_true, y_pred, model_name, save_dir):
    """Generates and saves a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    filename = f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path)
    plt.close()
    return filename

def plot_roc_curve(models_dict, X_test, y_test, save_dir):
    """
    Generates and saves a combined ROC curve for multiple models.
    models_dict: dict of {name: model_object}
    """
    plt.figure(figsize=(10, 8))
    
    for name, model in models_dict.items():
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        else:
            print(f"Skipping ROC for {name}: No probability/score method.")
            continue
            
        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Comparison')
    plt.legend(loc="lower right")
    plt.tight_layout()
    
    filename = "roc_curve_comparison.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path)
    plt.close()
    return filename

def plot_feature_importance(model, feature_names, save_dir):
    """
    Plots feature importance for a tree-based model.
    Note: Requires logic to extract feature names after preprocessing.
    """
    if not hasattr(model, 'feature_importances_'):
        print("Model does not have feature_importances_")
        return None
        
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Top 20 features
    top_n = 20
    indices = indices[:top_n]
    
    plt.figure(figsize=(12, 8))
    plt.title(f"Top {top_n} Feature Importances")
    plt.bar(range(len(indices)), importances[indices], align="center")
    
    # If feature names are available, use them
    if feature_names is not None and len(feature_names) == len(importances):
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=90)
    else:
        plt.xticks(range(len(indices)), indices)
        
    plt.tight_layout()
    filename = "feature_importance.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path)
    plt.close()
    return filename
