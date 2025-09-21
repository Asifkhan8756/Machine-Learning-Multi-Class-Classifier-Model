from preprocessing import *
from KNN import knn_forward_selection, run_knn
from svm import run_svm_comparison
from Bayes import run_bayes
from Hyperparameter_Optimization_RandomForest import random_forest_forward_selection, run_random_forest


x_train,x_test,y_train,y_test,column_name = load_and_preprocess()

# Run the optimized SVM model
run_svm_comparison(x_train, y_train)

selected_features = knn_forward_selection(x_train,y_train,x_test,y_test)
run_knn(x_train,y_train,x_test,y_test,selected_features)

run_bayes(x_train, y_train, x_test, y_test)

# Random Forest Classifier with feature selection and hyperparameter optimization
selected_features_rf = random_forest_forward_selection(x_train, y_train, x_test, y_test)
run_random_forest(x_train, y_train, x_test, y_test, selected_features_rf)