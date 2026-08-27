import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import os
import config

plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

def plot_rsi_timeseries(dates, rsi_scores, risk_levels):
    plt.figure(figsize=(12, 6))
    
    colors = {'Low': 'green', 'Moderate': 'yellow', 'High': 'orange', 'Critical': 'red'}
    c_list = [colors[r] for r in risk_levels]
    
    plt.scatter(dates, rsi_scores, c=c_list, s=10)
    plt.plot(dates, rsi_scores, alpha=0.3, color='gray')
    
    plt.axhline(25, color='green', linestyle='--', alpha=0.5)
    plt.axhline(50, color='yellow', linestyle='--', alpha=0.5)
    plt.axhline(75, color='orange', linestyle='--', alpha=0.5)
    
    plt.title('Risk Score Index (RSI) Time Series')
    plt.xlabel('Date')
    plt.ylabel('RSI Score')
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, 'rsi_timeseries.png'), dpi=300)
    plt.close()

def plot_roc_comparison(models_roc_data):
    plt.figure(figsize=(8, 8))
    for name, (fpr, tpr, auc_score) in models_roc_data.items():
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
        
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend(loc='lower right')
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, 'roc_comparison.png'), dpi=300)
    plt.close()

def plot_confusion_matrix(cm, model_name):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Extreme'], 
                yticklabels=['Normal', 'Extreme'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {model_name}')
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, f'confusion_matrix_{model_name}.png'), dpi=300)
    plt.close()

def plot_actual_vs_predicted(y_true, y_pred, model_name):
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, s=10)
    
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true, y_pred)
    plt.text(0.05, 0.95, f'R² = {r2:.3f}', transform=plt.gca().transAxes, fontsize=14,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
             
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'Actual vs Predicted - {model_name}')
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, f'actual_vs_predicted_{model_name}.png'), dpi=300)
    plt.close()

def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    if 'loss' in history and 'val_loss' in history:
        ax1.plot(history['loss'], label='Train Loss')
        ax1.plot(history['val_loss'], label='Val Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
    if 'mae' in history and 'val_mae' in history:
        ax2.plot(history['mae'], label='Train MAE')
        ax2.plot(history['val_mae'], label='Val MAE')
        ax2.set_title('Model MAE')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.legend()
        
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, 'training_history.png'), dpi=300)
    plt.close()

def plot_rainfall_distribution(rainfall_data):
    plt.figure(figsize=(10, 6))
    plt.hist(rainfall_data, bins=50, log=True, color='skyblue', edgecolor='black')
    
    threshold = np.percentile(rainfall_data, 95)
    plt.axvline(threshold, color='red', linestyle='dashed', linewidth=2, label=f'95th percentile ({threshold:.2f})')
    
    plt.title('Rainfall Distribution')
    plt.xlabel('Rainfall (mm)')
    plt.ylabel('Frequency (log scale)')
    plt.legend()
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, 'rainfall_distribution.png'), dpi=300)
    plt.close()

def plot_feature_correlation(df, feature_cols):
    plt.figure(figsize=(10, 8))
    corr = df[feature_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
    plt.title('Feature Correlation')
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, 'feature_correlation.png'), dpi=300)
    plt.close()

def plot_model_comparison_bar(comparison_df):
    metrics = ['R2', 'F1-Score', 'AUC-ROC']
    available_metrics = [m for m in metrics if m in comparison_df.columns]
    
    comparison_df[available_metrics].plot(kind='bar', figsize=(10, 6))
    plt.title('Model Comparison')
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    plt.legend(loc='lower right')
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, 'model_comparison_bar.png'), dpi=300)
    plt.close()

def plot_risk_distribution_pie(risk_dist):
    labels = list(risk_dist.keys())
    sizes = [info['count'] for info in risk_dist.values()]
    colors = ['green', 'yellow', 'orange', 'red']
    
    # Filter out empty classes
    labels = [l for i, l in enumerate(labels) if sizes[i] > 0]
    colors = [c for i, c in enumerate(colors) if sizes[i] > 0]
    sizes = [s for s in sizes if s > 0]
    
    plt.figure(figsize=(8, 8))
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140)
    plt.title('Risk Level Distribution')
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, 'risk_distribution_pie.png'), dpi=300)
    plt.close()

def plot_feature_importance(importance_dict, title='Feature Importance'):
    features = list(importance_dict.keys())
    importances = list(importance_dict.values())
    
    sorted_idx = np.argsort(importances)
    sorted_features = [features[i] for i in sorted_idx]
    sorted_importances = [importances[i] for i in sorted_idx]
    
    plt.figure(figsize=(10, 6))
    plt.barh(sorted_features, sorted_importances, color='steelblue')
    plt.title(title)
    plt.xlabel('Importance Score')
    
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, 'feature_importance.png'), dpi=300)
    plt.close()
