# RandomForest.py

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def random_forest_forward_selection(x_train, y_train, x_test, y_test):
    xSelected = []
    cRateBest = 0
    max_features = 10
    all_features = list(range(x_train.shape[1]))

    # Reshaping target variables to avoid warnings
    y_train = y_train.values.ravel()
    y_test = y_test.values.ravel()

    while len(xSelected) < max_features:
        cRate = [0] * len(all_features)
        for i, feature in enumerate(all_features):
            if feature not in xSelected:
                temp_features = xSelected + [feature]
                rf = RandomForestClassifier(random_state=42)
                rf.fit(x_train.iloc[:, temp_features], y_train)
                score = rf.score(x_test.iloc[:, temp_features], y_test)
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


def run_random_forest(x_train, y_train, x_test, y_test, selected_features):
    print("\nTesting different values of hyperparameters:")

    # Reshaping target variables to avoid warnings
    y_train = y_train.values.ravel()
    y_test = y_test.values.ravel()

    param_grid = {
        'n_estimators': [50, 100, 150],  # Number of trees in the forest
        'max_depth': [10, 20, None],      # Maximum depth of the tree
        'min_samples_split': [2, 5, 10],  # Minimum samples required to split a node
        'min_samples_leaf': [1, 2, 4],    # Minimum samples required at a leaf node
        'bootstrap': [True, False]        # Whether bootstrap samples are used
    }

    rf = RandomForestClassifier(random_state=42)

    # Use .iloc[] for correct column indexing based on the selected features
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)
    
    # Convert selected features to correct column indexing
    grid_search.fit(x_train.iloc[:, selected_features], y_train)  # Use .iloc[] to select columns correctly

    print(f"\nBest parameters found: {grid_search.best_params_}")
    best_rf = grid_search.best_estimator_

    # Evaluate the model on the test data
    y_pred = best_rf.predict(x_test.iloc[:, selected_features])  # Use .iloc[] here as well
    print("Accuracy: ", accuracy_score(y_test, y_pred))

    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - Random Forest")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()
