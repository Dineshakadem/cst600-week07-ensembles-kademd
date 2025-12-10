# src/boosting.py
from sklearn.ensemble import GradientBoostingClassifier

def train_boosting(X_train, y_train, n_estimators=100, learning_rate=0.1, max_depth=3):
    gb = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=42
    )
    gb.fit(X_train, y_train)
    return gb
