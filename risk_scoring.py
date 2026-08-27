import numpy as np
import pandas as pd
import os
import config

class RiskScorer:
    def __init__(self):
        # RSI levels and prevention strategies from config
        self.risk_levels = ['Low', 'Moderate', 'High', 'Critical']
        self.prevention_strategies = {
            'Low': 'Routine monitoring',
            'Moderate': 'Alert local authorities and standby readiness',
            'High': 'Mobilize emergency response teams and issue public warnings',
            'Critical': 'Mandatory evacuation and immediate emergency deployment'
        }

    def compute_rsi(self, predictions, y_min=None, y_max=None):
        if y_min is None:
            y_min = np.min(predictions)
        if y_max is None:
            y_max = np.max(predictions)
            
        if y_max == y_min:
            return np.zeros_like(predictions)
            
        rsi = (predictions - y_min) / (y_max - y_min) * 100
        rsi = np.clip(rsi, 0, 100)
        return rsi

    def classify_risk(self, rsi_scores):
        risk_levels = []
        for score in rsi_scores:
            if score <= 25:
                risk_levels.append('Low')
            elif score <= 50:
                risk_levels.append('Moderate')
            elif score <= 75:
                risk_levels.append('High')
            else:
                risk_levels.append('Critical')
        return risk_levels

    def get_prevention_strategy(self, risk_levels):
        strategies = [self.prevention_strategies.get(level, 'Unknown') for level in risk_levels]
        return strategies

    def create_risk_table(self, dates, rsi_scores, risk_levels, strategies):
        df = pd.DataFrame({
            'Date': dates,
            'RSI_Score': rsi_scores,
            'Risk_Level': risk_levels,
            'Prevention_Strategy': strategies
        })
        os.makedirs(config.TABLES_DIR, exist_ok=True)
        df.to_csv(os.path.join(config.TABLES_DIR, 'rsi_results.csv'), index=False)
        return df

    def get_risk_distribution(self, risk_levels):
        counts = pd.Series(risk_levels).value_counts()
        percentages = counts / len(risk_levels) * 100
        
        distribution = {}
        for level in self.risk_levels:
            distribution[level] = {
                'count': int(counts.get(level, 0)),
                'percentage': float(percentages.get(level, 0.0))
            }
        return distribution
