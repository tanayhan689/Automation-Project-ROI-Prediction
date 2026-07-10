"""
src package — Automation ROI Prediction
"""
from .preprocessing import load_data, engineer_features, get_feature_matrix, split_by_status
from .models import get_models, evaluate_models, train_final_model, test_set_metrics, get_feature_importance, save_model, load_model
from .visualize import (
    plot_target_distribution,
    plot_feature_correlations,
    plot_roi_by_category,
    plot_model_comparison,
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_roi_segments,
)
