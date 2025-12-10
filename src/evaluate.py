import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix
import numpy as np

def stability_cv(model, X_train, y_train, cv_splits=5):
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='f1')
    print(f"Stability CV F1: mean={scores.mean():.3f}, std={scores.std():.3f}")
    return scores

def plot_confusion_matrix(model, X_test, y_test, model_name="Model", save_path=None):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_feature_importances(model, feature_names, model_name="Model", save_path=None):
    """
    Plots feature importances. Supports single tree, boosting, and Bagging.
    Averages feature importances across all base estimators for Bagging.
    """
    try:
        # Single tree or boosting
        importances = model.feature_importances_
    except AttributeError:
        try:
            # Bagging: average all trees
            importances = np.mean([tree.feature_importances_ for tree in model.estimators_], axis=0)
        except AttributeError:
            print(f"{model_name} has no feature importances.")
            return
    
    indices = importances.argsort()[::-1]
    plt.figure(figsize=(8,6))
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90)
    plt.title(f"{model_name} Feature Importances")
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()

def plot_staged_metric(model, X_train, y_train, X_test, y_test, save_path=None):
    """Plot staged accuracy for Gradient Boosting"""
    try:
        staged_scores = [model.score(X_test, y_pred) for y_pred in model.staged_predict(X_test)]
        plt.figure(figsize=(6,4))
        plt.plot(range(1, len(staged_scores)+1), staged_scores, marker='o')
        plt.title("Boosting Test Accuracy per Estimator")
        plt.xlabel("Number of Estimators")
        plt.ylabel("Accuracy")
        plt.grid(True)
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        plt.show()
    except AttributeError:
        print("Model does not support staged_predict.")
