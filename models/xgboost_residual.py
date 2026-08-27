import numpy as np
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
import joblib
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class XGBoostResidualModel:
    def __init__(self):
        self.model = xgb.XGBRegressor(**config.XGB_PARAMS)
        
    def train(self, X_train, residuals_train, X_val=None, residuals_val=None):
        if X_val is not None and residuals_val is not None:
            self.model.fit(
                X_train, residuals_train,
                eval_set=[(X_val, residuals_val)],
                early_stopping_rounds=20,
                verbose=True
            )
        else:
            self.model.fit(X_train, residuals_train, verbose=True)
            
    def predict(self, X):
        return self.model.predict(X)
        
    def get_feature_importance(self):
        booster = self.model.get_booster()
        importance = booster.get_score(importance_type='weight')
        return importance
        
    def save(self, path):
        full_path = os.path.join(config.MODELS_DIR, path)
        joblib.dump(self.model, full_path)
        
    def load(self, path):
        full_path = os.path.join(config.MODELS_DIR, path)
        self.model = joblib.load(full_path)
