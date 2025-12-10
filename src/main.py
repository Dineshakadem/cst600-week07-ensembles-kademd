from data_load import load_data
from preprocess import create_pipeline
from base_tree import train_base_tree, evaluate_model
from bagging import train_bagging
from boosting import train_boosting
from evaluate import stability_cv, plot_confusion_matrix, plot_feature_importances, plot_staged_metric
from sklearn.model_selection import train_test_split
import os

def main():
    # Load data
    X, y, feature_names = load_data()
    
    # Create figures folder
    os.makedirs("figures", exist_ok=True)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Preprocessing
    pipeline = create_pipeline()
    X_train_proc = pipeline.fit_transform(X_train)
    X_test_proc = pipeline.transform(X_test)
    
    # Base Decision Tree
    dt = train_base_tree(X_train_proc, y_train)
    evaluate_model(dt, X_test_proc, y_test, "Decision Tree")
    stability_cv(dt, X_train_proc, y_train)
    plot_confusion_matrix(dt, X_test_proc, y_test, "Decision Tree", "figures/dt_confusion.png")
    plot_feature_importances(dt, feature_names, "Decision Tree", "figures/dt_features.png")
    
    # Bagging
    bag = train_bagging(X_train_proc, y_train)
    evaluate_model(bag, X_test_proc, y_test, "Bagging")
    stability_cv(bag, X_train_proc, y_train)
    plot_confusion_matrix(bag, X_test_proc, y_test, "Bagging", "figures/bag_confusion.png")
    plot_feature_importances(bag, feature_names, "Bagging", "figures/bag_features.png")
    
    # Boosting
    gb = train_boosting(X_train_proc, y_train)
    evaluate_model(gb, X_test_proc, y_test, "Gradient Boosting")
    stability_cv(gb, X_train_proc, y_train)
    plot_confusion_matrix(gb, X_test_proc, y_test, "Gradient Boosting", "figures/gb_confusion.png")
    plot_feature_importances(gb, feature_names, "Gradient Boosting", "figures/gb_features.png")
    plot_staged_metric(gb, X_train_proc, y_train, X_test_proc, y_test, "figures/gb_staged.png")

if __name__ == "__main__":
    main()
