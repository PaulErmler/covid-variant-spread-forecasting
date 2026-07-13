"""
Machine Learning configuration constants.

This module contains ML-specific constants for:
- Loss function names
- Metric names
- Task type identifiers
- Default hyperparameters
"""

# Task type identifiers
TASK_TYPE_NODE_PREDICTION = "node_prediction"
TASK_TYPE_LINK_PREDICTION = "link_prediction"
TASK_TYPE_EDGE_ATTRIBUTE = "edge_attribute"

# Loss function names
LOSS_MSE = "mse"
LOSS_MAE = "mae"
LOSS_BCE = "bce"
LOSS_BCE_WITH_LOGITS = "bce_with_logits"
LOSS_BCE_WITH_LOGITS_SPREAD = "bce_with_logits_spread"

# Metric names - Regression
METRIC_MSE = "mse"
METRIC_MAE = "mae"
METRIC_MALE = "male"
METRIC_MDA = "mda"  # mean directional accuracy (sign of change vs current value)

# Metric names - Classification
METRIC_ACCURACY = "accuracy"
METRIC_AUC_ROC = "auc_roc"
METRIC_PRECISION = "precision"
METRIC_RECALL = "recall"

# Metric names - Link Prediction (Edge metrics)
METRIC_EDGE_ACCURACY = "edge_accuracy"
METRIC_EDGE_PRECISION = "edge_precision"
METRIC_EDGE_RECALL = "edge_recall"
METRIC_EDGE_F1 = "edge_f1"
METRIC_EDGE_MCC = "edge_mcc"

# Metric names - First-time Edge metrics (novel edges only)
METRIC_FIRST_TIME_EDGE_ACCURACY = "first_time_edge_accuracy"
METRIC_FIRST_TIME_EDGE_PRECISION = "first_time_edge_precision"
METRIC_FIRST_TIME_EDGE_RECALL = "first_time_edge_recall"
METRIC_FIRST_TIME_EDGE_F1 = "first_time_edge_f1"
METRIC_FIRST_TIME_EDGE_MCC = "first_time_edge_mcc"

# Default epsilon for numerical stability
DEFAULT_EPSILON = 1e-8

# Default threshold for binary classification
DEFAULT_CLASSIFICATION_THRESHOLD = 0.5
