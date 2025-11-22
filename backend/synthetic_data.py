import numpy as np
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)

def generate_synthetic_data(
    n_samples: int = 1000,
    n_features: int = 10,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic data for strategic classification.
    
    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Labels (n_samples,)
        protected_attr: Protected attribute for fairness (n_samples,)
    """
    np.random.seed(random_state)
    
    # Generate features from normal distribution
    X = np.random.randn(n_samples, n_features)
    
    # Generate protected attribute (binary: 0 or 1)
    protected_attr = np.random.binomial(1, 0.5, n_samples)
    
    # Create true decision boundary
    # Positive class if weighted sum of features exceeds threshold
    weights = np.random.randn(n_features)
    decision_values = X @ weights + 0.3 * protected_attr  # Slight bias based on protected attribute
    
    # Add some noise
    decision_values += np.random.randn(n_samples) * 0.5
    
    # Binary labels
    y = (decision_values > 0).astype(int)
    
    # Normalize features to [0, 1] range for easier manipulation
    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0) + 1e-8)
    
    logger.info(f"Generated synthetic data: {n_samples} samples, {n_features} features")
    logger.info(f"Class distribution: {np.bincount(y)}")
    logger.info(f"Protected attribute distribution: {np.bincount(protected_attr)}")
    
    return X, y, protected_attr


def simulate_strategic_manipulation(
    X: np.ndarray,
    y_pred: np.ndarray,
    manipulation_budget: float = 1.0,
    cost_per_unit: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate how agents would manipulate features to improve their scores.
    
    Args:
        X: Original features
        y_pred: Model predictions
        manipulation_budget: Budget for feature manipulation
        cost_per_unit: Cost per unit of feature change
    
    Returns:
        X_manipulated: Manipulated features
        manipulation_cost: Cost incurred for manipulation
    """
    X_manipulated = X.copy()
    n_samples, n_features = X.shape
    
    # Agents with negative predictions try to improve
    negative_mask = y_pred < 0.5
    
    for i in range(n_samples):
        if negative_mask[i]:
            # Randomly select features to manipulate (prefer increasing values)
            manipulation_direction = np.random.randn(n_features)
            manipulation_direction = np.abs(manipulation_direction)  # Increase features
            manipulation_direction /= np.linalg.norm(manipulation_direction) + 1e-8
            
            # Apply manipulation within budget
            manipulation = manipulation_direction * manipulation_budget
            X_manipulated[i] += manipulation
            
            # Ensure values stay in valid range [0, 1]
            X_manipulated[i] = np.clip(X_manipulated[i], 0, 1)
    
    # Calculate manipulation cost
    manipulation_cost = cost_per_unit * np.sum((X_manipulated - X) ** 2, axis=1)
    
    logger.info(f"Strategic manipulation: {negative_mask.sum()} agents manipulated features")
    logger.info(f"Average manipulation cost: {manipulation_cost.mean():.4f}")
    
    return X_manipulated, manipulation_cost


def compute_fairness_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    protected_attr: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute fairness metrics: demographic parity and equal opportunity.
    
    Args:
        y_true: True labels
        y_pred: Predicted probabilities
        protected_attr: Protected attribute (0 or 1)
        threshold: Threshold for binary classification
    
    Returns:
        Dictionary of fairness metrics
    """
    y_pred_binary = (y_pred > threshold).astype(int)
    
    # Split by protected attribute
    group_0_mask = protected_attr == 0
    group_1_mask = protected_attr == 1
    
    # Demographic Parity: P(Ŷ=1|A=0) = P(Ŷ=1|A=1)
    positive_rate_0 = y_pred_binary[group_0_mask].mean() if group_0_mask.sum() > 0 else 0
    positive_rate_1 = y_pred_binary[group_1_mask].mean() if group_1_mask.sum() > 0 else 0
    demographic_parity = abs(positive_rate_0 - positive_rate_1)
    
    # Equal Opportunity: P(Ŷ=1|Y=1,A=0) = P(Ŷ=1|Y=1,A=1)
    true_positive_0 = y_pred_binary[(y_true == 1) & group_0_mask]
    true_positive_1 = y_pred_binary[(y_true == 1) & group_1_mask]
    tpr_0 = true_positive_0.mean() if len(true_positive_0) > 0 else 0
    tpr_1 = true_positive_1.mean() if len(true_positive_1) > 0 else 0
    equal_opportunity = abs(tpr_0 - tpr_1)
    
    # Overall accuracy by group
    accuracy_0 = (y_pred_binary[group_0_mask] == y_true[group_0_mask]).mean() if group_0_mask.sum() > 0 else 0
    accuracy_1 = (y_pred_binary[group_1_mask] == y_true[group_1_mask]).mean() if group_1_mask.sum() > 0 else 0
    
    return {
        'demographic_parity_difference': float(demographic_parity),
        'equal_opportunity_difference': float(equal_opportunity),
        'accuracy_group_0': float(accuracy_0),
        'accuracy_group_1': float(accuracy_1),
        'positive_rate_group_0': float(positive_rate_0),
        'positive_rate_group_1': float(positive_rate_1)
    }
