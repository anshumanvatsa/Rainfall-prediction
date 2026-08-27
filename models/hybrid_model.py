import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.bilstm_model import BiLSTMModel
from models.xgboost_residual import XGBoostResidualModel

class HybridModel:
    def __init__(self, input_shape, feature_names):
        self.input_shape = input_shape
        self.feature_names = feature_names
        self.bilstm = BiLSTMModel(input_shape)
        self.xgboost = XGBoostResidualModel()
        
    def train(self, X_seq_train, X_tab_train, y_train, X_seq_val, X_tab_val, y_val):
        print("Training BiLSTM model...")
        bilstm_history = self.bilstm.train(X_seq_train, y_train, X_seq_val, y_val)
        
        print("Predicting with BiLSTM to calculate residuals...")
        bilstm_preds_train = self.bilstm.predict(X_seq_train)
        bilstm_preds_val = self.bilstm.predict(X_seq_val)
        
        residuals_train = y_train - bilstm_preds_train
        residuals_val = y_val - bilstm_preds_val
        
        print("Training XGBoost on residuals...")
        self.xgboost.train(X_tab_train, residuals_train, X_tab_val, residuals_val)
        
        return bilstm_history
        
    def predict(self, X_seq, X_tab):
        bilstm_pred = self.bilstm.predict(X_seq)
        xgb_correction = self.xgboost.predict(X_tab)
        final = bilstm_pred + xgb_correction
        return final, bilstm_pred, xgb_correction
        
    def save(self):
        self.bilstm.save("bilstm_weights.pt")
        self.xgboost.save("xgboost_model.pkl")

    def load(self):
        self.bilstm.load("bilstm_weights.pt")
        self.xgboost.load("xgboost_model.pkl")
