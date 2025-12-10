from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

def train_bagging(X_train, y_train, n_estimators=50):
    bag = BaggingClassifier(
        estimator=DecisionTreeClassifier(max_depth=5, random_state=42),  # use 'estimator' instead of 'base_estimator'
        n_estimators=n_estimators,
        bootstrap=True,
        oob_score=True,
        random_state=42
    )
    bag.fit(X_train, y_train)
    print("OOB Score:", bag.oob_score_)
    return bag
