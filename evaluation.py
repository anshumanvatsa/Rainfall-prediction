import numpy as np
import pandas as pd
import os
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
import config

class ModelEvaluator:
    def __init__(self):
        pass

    def regression_metrics(self, y_true, y_pred):
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        # Nash-Sutcliffe Efficiency
        mean_actual = np.mean(y_true)
        nse = 1 - (np.sum((y_true - y_pred)**2) / np.sum((y_true - mean_actual)**2))
        
        return {
            'R2': r2,
            'RMSE': rmse,
            'MAE': mae,
            'NSE': nse
        }

    def classification_metrics(self, y_true_binary, y_pred_binary, y_pred_proba=None):
        acc = accuracy_score(y_true_binary, y_pred_binary)
        prec = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        rec = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
        
        metrics = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        }
        
        if y_pred_proba is not None:
            metrics['AUC-ROC'] = roc_auc_score(y_true_binary, y_pred_proba)
            
        return metrics

    def evaluate_model(self, name, y_true, y_pred, extreme_threshold):
        reg_metrics = self.regression_metrics(y_true, y_pred)
        
        y_true_binary = (y_true > extreme_threshold).astype(int)
        y_pred_binary = (y_pred > extreme_threshold).astype(int)
        
        # Scaling pred to 0-1 for pseudo-probabilities
        y_pred_proba = np.clip((y_pred - np.min(y_pred))/(np.max(y_pred)-np.min(y_pred)+1e-8), 0, 1)
        
        cls_metrics = self.classification_metrics(y_true_binary, y_pred_binary, y_pred_proba)
        
        return {**reg_metrics, **cls_metrics}

    def compare_models(self, results_dict):
        df = pd.DataFrame.from_dict(results_dict, orient='index')
        os.makedirs(config.TABLES_DIR, exist_ok=True)
        df.to_csv(os.path.join(config.TABLES_DIR, 'model_comparison.csv'))
        
        print("Model Comparison:")
        print(df.to_string())
        
        return df

    def get_confusion_matrix(self, y_true_binary, y_pred_binary):
        return confusion_matrix(y_true_binary, y_pred_binary)

    def get_roc_curve(self, y_true_binary, y_pred_proba):
        fpr, tpr, thresholds = roc_curve(y_true_binary, y_pred_proba)
        return fpr, tpr, thresholds
