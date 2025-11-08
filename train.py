#!/usr/bin/env python
# coding: utf-8

import os
import pickle

import pandas as pd
from sklearn import svm
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    # Load dataset
    diabetes = pd.read_csv('diabetes.csv')
    X = diabetes.drop('Outcome', axis=1)
    y = diabetes['Outcome']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Define models
    models = [
        svm.SVC(probability=True),
        KNeighborsClassifier(),
        LogisticRegression(max_iter=1000),
        DecisionTreeClassifier(),
    ]

    # Hyperparameter grids
    param_grids = {
        svm.SVC: {
            'kernel': ['linear', 'rbf', 'poly'],
            'C': [0.1, 1, 10],
        },
        KNeighborsClassifier: {
            'n_neighbors': [3, 5, 10],
            'weights': ['uniform', 'distance'],
        },
        LogisticRegression: {
            'penalty': ['l1', 'l2'],
            'C': [0.1, 1, 10],
            'solver': ['liblinear', 'saga'],
        },
        DecisionTreeClassifier: {
            'criterion': ['gini', 'entropy'],
            'max_depth': [None, 5, 10],
        },
    }

    # Tune models
    tuned_models = []
    for model in models:
        model_class = type(model)
        model_name = model_class.__name__
        try:
            grid_search = GridSearchCV(model, param_grids[model_class], cv=5, n_jobs=-1, verbose=1)
            grid_search.fit(X_train, y_train)
            tuned_models.append(grid_search.best_estimator_)
        except Exception:
            tuned_models.append(model)

    # Train and evaluate tuned models
    for model in tuned_models:
        model_name = type(model).__name__
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        print(f"Model: {model_name}")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
        print(classification_report(y_test, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print()

    # Voting classifier
    voting_classifier = VotingClassifier(
        estimators=[
            ('svm', tuned_models[0]),
            ('knn', tuned_models[1]),
            ('lr', tuned_models[2]),
            ('dt', tuned_models[3]),
        ],
        voting='hard',
    )
    voting_classifier.fit(X_train, y_train)

    # Evaluate voting classifier
    y_pred = voting_classifier.predict(X_test)
    print(f"Voting Classifier Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save models next to script
    current_directory = os.path.dirname(os.path.realpath(__file__))
    for model in tuned_models:
        model_name = type(model).__name__
        model_file_path = os.path.join(current_directory, f"{model_name}_model.pkl")
        with open(model_file_path, 'wb') as f_out:
            pickle.dump(model, f_out)
        print(f"Saved {model_name} to {model_file_path}")

    voting_classifier_file_path = os.path.join(current_directory, 'voting_classifier.pkl')
    with open(voting_classifier_file_path, 'wb') as f_out:
        pickle.dump(voting_classifier, f_out)
    print(f"Saved voting classifier to {voting_classifier_file_path}")


if __name__ == '__main__':
    main() 