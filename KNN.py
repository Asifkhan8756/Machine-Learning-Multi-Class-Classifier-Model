import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def knn_forward_selection(x_train, y_train, x_test, y_test):
    xSelected = []
    cRateBest = 0
    max_features = 10
    all_features = list(x_train.columns)

    while len(xSelected) < max_features:
        cRate = [0] * len(all_features)
        for i, feature in enumerate(all_features):
            if feature not in xSelected:
                temp_features = xSelected + [feature]
                knn = KNeighborsClassifier(n_neighbors=5)
                knn.fit(x_train[temp_features], list(y_train[0]))
                score = knn.score(x_test[temp_features], list(y_test[0]))
                cRate[i] = score

        max_score = max(cRate)
        best_feature_index = cRate.index(max_score)

        if max_score > cRateBest:
            xSelected.append(all_features[best_feature_index])
            cRateBest = max_score
        else:
            break

    print("\nSelected features (Forward Selection):", xSelected)
    return xSelected

def run_knn(x_train, y_train, x_test, y_test, selected_features):
    print("\nTesting different values of k (neighbors):")
    best_k = 1
    best_acc = 0

    for k in range(1, 11):
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(x_train[selected_features], list(y_train[0]))
        y_pred = knn.predict(x_test[selected_features])
        acc = accuracy_score(y_test, y_pred)
        print(f"k = {k}, Accuracy = {acc:.3f}")

        if acc > best_acc:
            best_acc = acc
            best_k = k

    print(f"\nBest k: {best_k} with Accuracy = {best_acc:.3f}")

    # Now run KNN with best k
    knn = KNeighborsClassifier(n_neighbors=best_k)
    knn.fit(x_train[selected_features], list(y_train[0]))
    y_pred = knn.predict(x_test[selected_features])

    print("\nKNN Classifier Results (Best k):")
    print("Accuracy:", accuracy_score(y_test, y_pred))

    plt.figure()
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - KNN (k={best_k})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
