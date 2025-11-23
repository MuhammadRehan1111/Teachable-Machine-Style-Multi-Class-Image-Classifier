import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib


class LogisticRegressionTrainer:
    def __init__(self, model_save_path='models/logistic_regression.pkl'):
        self.model_save_path = model_save_path
        self.model = LogisticRegression(max_iter=1000)

    def train(self, X, y):
        # split dataset into training and validation
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        cm = confusion_matrix(y_val, y_pred)

        # Save the model
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)
        joblib.dump(self.model, self.model_save_path)

        return acc, cm

    def predict(self, X):

        return self.model.predict(X)
