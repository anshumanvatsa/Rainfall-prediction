import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import config

class SHAPExplainer:
    def __init__(self, xgboost_model, feature_names):
        self.model = xgboost_model
        self.feature_names = feature_names
        self.explainer = shap.TreeExplainer(xgboost_model)
        self.shap_values = None

    def compute_shap_values(self, X_tab):
        self.shap_values = self.explainer.shap_values(X_tab)
        return self.shap_values

    def get_feature_ranking(self):
        if self.shap_values is None:
            raise ValueError("Compute shap values first.")
            
        mean_shap = np.abs(self.shap_values).mean(axis=0)
        
        df = pd.DataFrame({
            'Feature': self.feature_names,
            'Mean_SHAP': mean_shap
        })
        df = df.sort_values('Mean_SHAP', ascending=False).reset_index(drop=True)
        df['Rank'] = df.index + 1
        
        os.makedirs(config.TABLES_DIR, exist_ok=True)
        df.to_csv(os.path.join(config.TABLES_DIR, 'shap_rankings.csv'), index=False)
        return df

    def plot_summary(self, X_tab, save_path=None):
        if self.shap_values is None:
            self.compute_shap_values(X_tab)
            
        plt.figure()
        shap.summary_plot(self.shap_values, X_tab, feature_names=self.feature_names, plot_type='bar', show=False)
        
        if save_path is None:
            os.makedirs(config.FIGURES_DIR, exist_ok=True)
            save_path = os.path.join(config.FIGURES_DIR, 'shap_summary.png')
            
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_beeswarm(self, X_tab, save_path=None):
        if self.shap_values is None:
            self.compute_shap_values(X_tab)
            
        plt.figure()
        shap.summary_plot(self.shap_values, X_tab, feature_names=self.feature_names, show=False)
        
        if save_path is None:
            os.makedirs(config.FIGURES_DIR, exist_ok=True)
            save_path = os.path.join(config.FIGURES_DIR, 'shap_beeswarm.png')
            
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_force_single(self, X_tab, idx, save_path=None):
        if self.shap_values is None:
            self.compute_shap_values(X_tab)
            
        # Force plot
        p = shap.force_plot(self.explainer.expected_value, self.shap_values[idx,:], X_tab[idx,:], feature_names=self.feature_names, matplotlib=True, show=False)
        
        if save_path is None:
            os.makedirs(config.FIGURES_DIR, exist_ok=True)
            save_path = os.path.join(config.FIGURES_DIR, f'shap_force_{idx}.png')
            
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save HTML version
        html_path = save_path.replace('.png', '.html')
        html = shap.force_plot(self.explainer.expected_value, self.shap_values[idx,:], X_tab[idx,:], feature_names=self.feature_names)
        shap.save_html(html_path, html)

    def get_causative_factors_table(self):
        ranking_df = self.get_feature_ranking()
        
        meaning_mapping = {
            'rainfall_mm': 'Direct precipitation intensity',
            'rain_3day': 'Soil saturation from antecedent rainfall',
            'rain_7day': 'Extended wet period indicating sustained moisture',
            'relative_humidity': 'Atmospheric moisture availability',
            'sst_anomaly': 'Sea surface temperature driving cyclonic activity',
            'enso_oni': 'Large-scale climate forcing',
            'surface_pressure': 'Low pressure indicating storm development',
            'wind_speed': 'Moisture transport mechanism',
            'dewpoint_temp': 'Atmospheric moisture content indicator',
            'soil_moisture': 'Ground water absorption capacity'
        }
        
        relevance_mapping = {
            'rainfall_mm': 'High', 'rain_3day': 'High', 'rain_7day': 'High',
            'relative_humidity': 'Medium', 'sst_anomaly': 'Medium', 'enso_oni': 'Low',
            'surface_pressure': 'Medium', 'wind_speed': 'Medium', 'dewpoint_temp': 'Medium',
            'soil_moisture': 'High'
        }
        
        ranking_df['Physical_Meaning'] = ranking_df['Feature'].map(meaning_mapping)
        ranking_df['Prevention_Relevance'] = ranking_df['Feature'].map(relevance_mapping)
        
        return ranking_df[['Rank', 'Feature', 'Mean_SHAP', 'Physical_Meaning', 'Prevention_Relevance']]
