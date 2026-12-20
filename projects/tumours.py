"""Tell malignant from benign tumours, where a missed case is the worst mistake.

Run from the main folder: python -m projects.tumours
This is a learning exercise, not medical software.
"""

from sklearn.datasets import load_breast_cancer

from mlscratch.decision_tree import DecisionTreeClassifier
from mlscratch.knn import KNNClassifier
from mlscratch.logistic_regression import LogisticRegression
from mlscratch.metrics import accuracy, precision_recall_f1
from mlscratch.naive_bayes import GaussianNB
from mlscratch.preprocessing import StandardScaler, train_test_split


def report(name, y_test, guess):
    precision, recall, _ = precision_recall_f1(y_test, guess)
    print(f"{name:24} {accuracy(y_test, guess):8.1%} {precision:10.1%} {recall:8.1%}")


def main():
    data = load_breast_cancer()
    y = (data.target == 0).astype(int)  # the dataset uses 0 for malignant
    X_train, X_test, y_train, y_test = train_test_split(data.data, y)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    print(f"{len(y_test)} test tumours, {y_test.sum()} of them malignant\n")
    print(f"{'model':24} {'accuracy':>8} {'precision':>10} {'recall':>8}")
    models = {
        "logistic regression": LogisticRegression(l2=0.01),
        "5 nearest neighbours": KNNClassifier(k=5),
        "naive Bayes": GaussianNB(),
        "decision tree": DecisionTreeClassifier(max_depth=4),
    }
    for name, model in models.items():
        report(name, y_test, model.fit(X_train, y_train).predict(X_test))

    print("\nLogistic regression, raising the alarm at a lower probability:")
    for threshold in (0.5, 0.3, 0.1):
        guess = models["logistic regression"].predict(X_test, threshold)
        report(f"  alarm from {threshold:.0%}", y_test, guess)


if __name__ == "__main__":
    main()
