# ==============================================================================
# Extreme Rainfall Risk Scoring System â€” Main Pipeline
# ==============================================================================
# This script runs the complete ML pipeline:
# 1. Download real datasets (ERA5 + NOAA ONI)
# 2. Preprocess & feature engineer
# 3. Train BiLSTM â†’ compute residuals â†’ Train XGBoost
# 4. Train baseline models for comparison
# 5. Compute RSI scores + SHAP explainability
# 6. Evaluate all models & generate IEEE publication figures
# ==============================================================================

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF info messages

import config

def step1_download_data():
    """Download real datasets from Open-Meteo (ERA5) and NOAA."""
    print("\n" + "="*70)
    print("STEP 1: DOWNLOADING REAL DATASETS")
    print("="*70)
    
    combined_path = os.path.join(config.RAW_DATA_DIR, 'combined_dataset.csv')
    if os.path.exists(combined_path):
        print(f"Dataset already exists at {combined_path}")
        print("Skipping download. Delete the file to re-download.")
        return True
    
    # Import and run download
    sys.path.insert(0, os.path.join(config.PROJECT_ROOT, 'data'))
    from data.download_data import download_era5_data, download_oni_data, create_combined_dataset
    
    era5_df = download_era5_data()
    oni_df = download_oni_data()
    
    if era5_df.empty:
        print("ERROR: Failed to download ERA5 data!")
        return False
    
    create_combined_dataset(era5_df, oni_df)
    print("âœ“ Data download complete!")
    return True


def step2_preprocess():
    """Preprocess data and engineer features."""
    print("\n" + "="*70)
    print("STEP 2: PREPROCESSING & FEATURE ENGINEERING")
    print("="*70)
    
    from preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor()
    data = preprocessor.prepare_data(lookback=config.LOOKBACK_WINDOW)
    
    print(f"\nDataset shapes:")
    print(f"  X_seq_train: {data['X_seq_train'].shape}")
    print(f"  X_seq_val:   {data['X_seq_val'].shape}")
    print(f"  X_seq_test:  {data['X_seq_test'].shape}")
    print(f"  X_tab_train: {data['X_tab_train'].shape}")
    print(f"  y_train:     {data['y_train'].shape}")
    print(f"  Features:    {data['feature_names']}")
    print("âœ“ Preprocessing complete!")
    return data


def step3_train_hybrid(data):
    """Train the Hybrid BiLSTM + XGBoost model."""
    print("\n" + "="*70)
    print("STEP 3: TRAINING HYBRID BiLSTM + XGBoost MODEL")
    print("="*70)
    
    from models.hybrid_model import HybridModel
    
    input_shape = (data['X_seq_train'].shape[1], data['X_seq_train'].shape[2])
    hybrid = HybridModel(input_shape, data['feature_names'])
    
    history = hybrid.train(
        data['X_seq_train'], data['X_tab_train'], data['y_train'],
        data['X_seq_val'], data['X_tab_val'], data['y_val']
    )
    
    # Predictions on test set
    final_pred, bilstm_pred, xgb_correction = hybrid.predict(
        data['X_seq_test'], data['X_tab_test']
    )
    
    # Save models
    hybrid.save()
    
    print("âœ“ Hybrid model training complete!")
    return hybrid, history, final_pred, bilstm_pred, xgb_correction


def step4_train_baselines(data):
    """Train standalone baseline models for comparison."""
    print("\n" + "="*70)
    print("STEP 4: TRAINING BASELINE MODELS")
    print("="*70)
    
    baseline_preds = {}
    
    # --- Standalone BiLSTM ---
    print("\n--- Training Standalone BiLSTM ---")
    from models.bilstm_model import BiLSTMModel
    input_shape = (data['X_seq_train'].shape[1], data['X_seq_train'].shape[2])
    standalone_bilstm = BiLSTMModel(input_shape)
    standalone_bilstm.train(
        data['X_seq_train'], data['y_train'],
        data['X_seq_val'], data['y_val']
    )
    baseline_preds['Standalone BiLSTM'] = standalone_bilstm.predict(data['X_seq_test'])
    
    # --- Standalone XGBoost ---
    print("\n--- Training Standalone XGBoost ---")
    from models.xgboost_residual import XGBoostResidualModel
    standalone_xgb = XGBoostResidualModel()
    standalone_xgb.train(
        data['X_tab_train'], data['y_train'],
        data['X_tab_val'], data['y_val']
    )
    baseline_preds['Standalone XGBoost'] = standalone_xgb.predict(data['X_tab_test'])
    
    # --- Random Forest ---
    print("\n--- Training Random Forest ---")
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(data['X_tab_train'], data['y_train'])
    baseline_preds['Random Forest'] = rf.predict(data['X_tab_test'])
    
    print("âœ“ Baseline training complete!")
    return baseline_preds


def step5_evaluate(data, hybrid_pred, baseline_preds):
    """Evaluate all models and create comparison table."""
    print("\n" + "="*70)
    print("STEP 5: MODEL EVALUATION")
    print("="*70)
    
    from evaluation import ModelEvaluator
    evaluator = ModelEvaluator()
    
    y_test = data['y_test']
    
    # Determine extreme threshold from the training data
    extreme_threshold = 0.5  # Since labels are binary (0/1)
    
    results = {}
    
    # Evaluate Hybrid model
    results['Hybrid BiLSTM+XGBoost'] = evaluator.evaluate_model(
        'Hybrid BiLSTM+XGBoost', y_test, hybrid_pred, extreme_threshold
    )
    
    # Evaluate baselines
    for name, pred in baseline_preds.items():
        results[name] = evaluator.evaluate_model(name, y_test, pred, extreme_threshold)
    
    comparison_df = evaluator.compare_models(results)
    
    # Get ROC curves for visualization
    roc_data = {}
    for name, pred in {**{'Hybrid BiLSTM+XGBoost': hybrid_pred}, **baseline_preds}.items():
        y_pred_proba = np.clip(
            (pred - np.min(pred)) / (np.max(pred) - np.min(pred) + 1e-8), 0, 1
        )
        y_binary = (y_test > extreme_threshold).astype(int)
        fpr, tpr, _ = evaluator.get_roc_curve(y_binary, y_pred_proba)
        from sklearn.metrics import auc
        auc_score = auc(fpr, tpr)
        roc_data[name] = (fpr, tpr, auc_score)
    
    # Confusion matrix for hybrid model
    y_binary = (y_test > extreme_threshold).astype(int)
    hybrid_binary = (hybrid_pred > extreme_threshold).astype(int)
    cm = evaluator.get_confusion_matrix(y_binary, hybrid_binary)
    
    print("âœ“ Evaluation complete!")
    return comparison_df, roc_data, cm, results


def step6_risk_scoring(data, hybrid_pred):
    """Compute Risk Score Index (RSI) and map prevention strategies."""
    print("\n" + "="*70)
    print("STEP 6: RISK SCORE INDEX (RSI) COMPUTATION")
    print("="*70)
    
    from risk_scoring import RiskScorer
    scorer = RiskScorer()
    
    # Compute RSI
    rsi_scores = scorer.compute_rsi(hybrid_pred)
    risk_levels = scorer.classify_risk(rsi_scores)
    strategies = scorer.get_prevention_strategy(risk_levels)
    
    # Create risk table
    dates = data.get('dates_test', np.arange(len(rsi_scores)))
    risk_table = scorer.create_risk_table(dates, rsi_scores, risk_levels, strategies)
    
    # Risk distribution
    risk_dist = scorer.get_risk_distribution(risk_levels)
    
    print("\nRisk Level Distribution:")
    for level, info in risk_dist.items():
        print(f"  {level}: {info['count']} samples ({info['percentage']:.1f}%)")
    
    print("âœ“ RSI computation complete!")
    return rsi_scores, risk_levels, strategies, risk_dist


def step7_shap_analysis(hybrid_model, data):
    """Run SHAP explainability analysis."""
    print("\n" + "="*70)
    print("STEP 7: SHAP EXPLAINABILITY ANALYSIS")
    print("="*70)
    
    from explainability import SHAPExplainer
    
    # Use XGBoost component for SHAP (TreeSHAP is fast and exact)
    xgb_model = hybrid_model.xgboost.model
    explainer = SHAPExplainer(xgb_model, data['feature_names'])
    
    # Compute SHAP values on test set
    X_tab_test = data['X_tab_test']
    shap_values = explainer.compute_shap_values(X_tab_test)
    
    # Feature ranking
    ranking_df = explainer.get_feature_ranking()
    print("\nSHAP Feature Ranking:")
    print(ranking_df.to_string())
    
    # Causative factors table
    causative_df = explainer.get_causative_factors_table()
    causative_df.to_csv(os.path.join(config.TABLES_DIR, 'causative_factors.csv'), index=False)
    print("\nCausative Factors:")
    print(causative_df.to_string())
    
    # Generate SHAP plots
    try:
        explainer.plot_summary(X_tab_test)
        print("  âœ“ SHAP summary bar plot saved")
    except Exception as e:
        print(f"  âš  SHAP summary plot failed: {e}")
    
    try:
        explainer.plot_beeswarm(X_tab_test)
        print("  âœ“ SHAP beeswarm plot saved")
    except Exception as e:
        print(f"  âš  SHAP beeswarm plot failed: {e}")
    
    # Force plot for an extreme event
    extreme_indices = np.where(data['y_test'] > 0.5)[0]
    if len(extreme_indices) > 0:
        try:
            explainer.plot_force_single(X_tab_test, extreme_indices[0])
            print("  âœ“ SHAP force plot saved")
        except Exception as e:
            print(f"  âš  SHAP force plot failed: {e}")
    
    print("âœ“ SHAP analysis complete!")
    return explainer, ranking_df, causative_df


def step8_generate_figures(data, hybrid_pred, baseline_preds, history,
                           rsi_scores, risk_levels, risk_dist,
                           roc_data, cm, comparison_df):
    """Generate all IEEE publication figures."""
    print("\n" + "="*70)
    print("STEP 8: GENERATING PUBLICATION FIGURES")
    print("="*70)
    
    import visualizations as viz
    
    y_test = data['y_test']
    dates_test = data.get('dates_test', np.arange(len(y_test)))
    
    # 1. RSI Time-Series
    try:
        viz.plot_rsi_timeseries(dates_test[:len(rsi_scores)], rsi_scores, risk_levels)
        print("  âœ“ RSI time-series plot saved")
    except Exception as e:
        print(f"  âš  RSI time-series plot failed: {e}")
    
    # 2. ROC Comparison
    try:
        viz.plot_roc_comparison(roc_data)
        print("  âœ“ ROC comparison plot saved")
    except Exception as e:
        print(f"  âš  ROC comparison failed: {e}")
    
    # 3. Confusion Matrix
    try:
        viz.plot_confusion_matrix(cm, 'Hybrid_BiLSTM_XGBoost')
        print("  âœ“ Confusion matrix plot saved")
    except Exception as e:
        print(f"  âš  Confusion matrix failed: {e}")
    
    # 4. Actual vs Predicted
    try:
        viz.plot_actual_vs_predicted(y_test, hybrid_pred, 'Hybrid_BiLSTM_XGBoost')
        print("  âœ“ Actual vs predicted plot saved")
    except Exception as e:
        print(f"  âš  Actual vs predicted failed: {e}")
    
    # 5. Training History
    try:
        history_dict = history.history if hasattr(history, 'history') else history
        viz.plot_training_history(history_dict)
        print("  âœ“ Training history plot saved")
    except Exception as e:
        print(f"  âš  Training history failed: {e}")
    
    # 6. Rainfall Distribution (load original data)
    try:
        raw_df = pd.read_csv(os.path.join(config.RAW_DATA_DIR, 'combined_dataset.csv'))
        rainfall = raw_df['rainfall_mm'].dropna().values
        viz.plot_rainfall_distribution(rainfall)
        print("  âœ“ Rainfall distribution plot saved")
    except Exception as e:
        print(f"  âš  Rainfall distribution failed: {e}")
    
    # 7. Feature Correlation
    try:
        raw_df = pd.read_csv(os.path.join(config.RAW_DATA_DIR, 'combined_dataset.csv'))
        feature_cols = [c for c in config.CAUSATIVE_FEATURES if c in raw_df.columns]
        if feature_cols:
            viz.plot_feature_correlation(raw_df, feature_cols)
            print("  âœ“ Feature correlation plot saved")
    except Exception as e:
        print(f"  âš  Feature correlation failed: {e}")
    
    # 8. Model Comparison Bar
    try:
        viz.plot_model_comparison_bar(comparison_df)
        print("  âœ“ Model comparison bar chart saved")
    except Exception as e:
        print(f"  âš  Model comparison bar failed: {e}")
    
    # 9. Risk Distribution Pie
    try:
        viz.plot_risk_distribution_pie(risk_dist)
        print("  âœ“ Risk distribution pie chart saved")
    except Exception as e:
        print(f"  âš  Risk distribution pie failed: {e}")
    
    print("âœ“ All figures generated!")


def print_final_summary(comparison_df, rsi_dist, causative_df):
    """Print final summary of results."""
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    
    print("\nðŸ“Š MODEL COMPARISON TABLE:")
    print(comparison_df.to_string())
    
    print("\nðŸ“ˆ RISK SCORE DISTRIBUTION:")
    for level, info in rsi_dist.items():
        bar = "â–ˆ" * int(info['percentage'] / 2)
        print(f"  {level:10s}: {info['count']:5d} ({info['percentage']:5.1f}%) {bar}")
    
    if causative_df is not None:
        print("\nðŸ” TOP CAUSATIVE FACTORS (by SHAP):")
        for _, row in causative_df.head(5).iterrows():
            print(f"  #{int(row['Rank'])}: {row['Feature']:20s} (SHAP={row['Mean_SHAP']:.4f}) â€” {row['Physical_Meaning']}")
    
    print(f"\nðŸ“ Results saved to: {config.RESULTS_DIR}")
    print(f"   Figures: {config.FIGURES_DIR}")
    print(f"   Tables:  {config.TABLES_DIR}")
    print(f"   Models:  {config.MODELS_DIR}")
    print("\n" + "="*70)
    print("PIPELINE COMPLETE â€” Ready for IEEE paper writing!")
    print("="*70)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == '__main__':
    print("="*70)
    print("EXTREME RAINFALL RISK SCORING SYSTEM")
    print("Hybrid BiLSTM + XGBoost with SHAP Explainability")
    print("Study Area: South India (Tamil Nadu + Kerala)")
    print("Data Period: 2000â€“2023 (ERA5 Reanalysis + NOAA ONI)")
    print("="*70)
    
    # Step 1: Download Data
    success = step1_download_data()
    if not success:
        print("FATAL: Data download failed. Exiting.")
        sys.exit(1)
    
    # Step 2: Preprocess
    data = step2_preprocess()
    
    # Step 3: Train Hybrid Model
    hybrid_model, history, hybrid_pred, bilstm_pred, xgb_correction = step3_train_hybrid(data)
    
    # Step 4: Train Baselines
    baseline_preds = step4_train_baselines(data)
    
    # Step 5: Evaluate All Models
    comparison_df, roc_data, cm, results = step5_evaluate(data, hybrid_pred, baseline_preds)
    
    # Step 6: Risk Scoring
    rsi_scores, risk_levels, strategies, risk_dist = step6_risk_scoring(data, hybrid_pred)
    
    # Step 7: SHAP Analysis
    explainer, ranking_df, causative_df = step7_shap_analysis(hybrid_model, data)
    
    # Step 8: Generate Figures
    step8_generate_figures(
        data, hybrid_pred, baseline_preds, history,
        rsi_scores, risk_levels, risk_dist,
        roc_data, cm, comparison_df
    )
    
    # Final Summary
    print_final_summary(comparison_df, risk_dist, causative_df)

