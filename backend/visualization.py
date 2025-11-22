import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List
import io
import base64
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10

def plot_training_curves(histories: Dict[str, Dict], output_path: str = None) -> str:
    """
    Plot training loss and accuracy curves for all models.
    
    Returns:
        Base64 encoded image string
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {'baseline': '#3498db', 'strategic': '#e74c3c', 'stackelberg': '#2ecc71'}
    
    # Plot loss
    for model_name, history in histories.items():
        if 'loss' in history and len(history['loss']) > 0:
            ax1.plot(history['loss'], label=model_name.capitalize(), 
                    color=colors.get(model_name, '#95a5a6'), linewidth=2)
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracy
    for model_name, history in histories.items():
        if 'accuracy' in history and len(history['accuracy']) > 0:
            ax2.plot(history['accuracy'], label=model_name.capitalize(), 
                    color=colors.get(model_name, '#95a5a6'), linewidth=2)
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(img_str)
    
    return img_str


def plot_fairness_comparison(fairness_metrics: Dict[str, Dict], output_path: str = None) -> str:
    """
    Plot fairness metrics comparison across models.
    
    Returns:
        Base64 encoded image string
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    models = list(fairness_metrics.keys())
    demographic_parity = [fairness_metrics[m].get('demographic_parity_difference', 0) for m in models]
    equal_opportunity = [fairness_metrics[m].get('equal_opportunity_difference', 0) for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    # Demographic Parity
    bars1 = ax1.bar(x, demographic_parity, width, 
                    color=['#3498db', '#e74c3c', '#2ecc71'][:len(models)], alpha=0.8)
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Demographic Parity Difference', fontsize=12)
    ax1.set_title('Demographic Parity (Lower is Better)', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.capitalize() for m in models])
    ax1.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax1.grid(True, alpha=0.3)
    
    # Equal Opportunity
    bars2 = ax2.bar(x, equal_opportunity, width, 
                    color=['#3498db', '#e74c3c', '#2ecc71'][:len(models)], alpha=0.8)
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Equal Opportunity Difference', fontsize=12)
    ax2.set_title('Equal Opportunity (Lower is Better)', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.capitalize() for m in models])
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(img_str)
    
    return img_str


def plot_robustness_analysis(models_performance: Dict[str, List[float]], 
                            manipulation_budgets: List[float],
                            output_path: str = None) -> str:
    """
    Plot model robustness under different manipulation budgets.
    
    Returns:
        Base64 encoded image string
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {'baseline': '#3498db', 'strategic': '#e74c3c', 'stackelberg': '#2ecc71'}
    markers = {'baseline': 'o', 'strategic': 's', 'stackelberg': '^'}
    
    for model_name, accuracies in models_performance.items():
        ax.plot(manipulation_budgets, accuracies, 
               label=model_name.capitalize(),
               color=colors.get(model_name, '#95a5a6'),
               marker=markers.get(model_name, 'o'),
               linewidth=2.5,
               markersize=8)
    
    ax.set_xlabel('Manipulation Budget', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Model Robustness vs Strategic Manipulation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(img_str)
    
    return img_str


def plot_model_comparison_table(comparison_data: Dict[str, Dict], output_path: str = None) -> str:
    """
    Create a visual comparison table of model metrics.
    
    Returns:
        Base64 encoded image string
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')
    
    models = list(comparison_data.keys())
    metrics = ['Accuracy', 'Fairness Score', 'Robustness', 'Training Time']
    
    table_data = []
    for model in models:
        data = comparison_data[model]
        row = [
            model.capitalize(),
            f"{data.get('accuracy', 0):.3f}",
            f"{data.get('fairness_score', 0):.3f}",
            f"{data.get('robustness', 0):.3f}",
            f"{data.get('training_time', 0):.2f}s"
        ]
        table_data.append(row)
    
    table = ax.table(cellText=table_data, 
                    colLabels=['Model'] + metrics,
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.15, 0.15, 0.2, 0.15, 0.2])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # Style header
    for i in range(len(metrics) + 1):
        cell = table[(0, i)]
        cell.set_facecolor('#34495e')
        cell.set_text_props(weight='bold', color='white')
    
    # Color rows
    colors_map = {'baseline': '#ebf5fb', 'strategic': '#fadbd8', 'stackelberg': '#d5f4e6'}
    for i, model in enumerate(models):
        for j in range(len(metrics) + 1):
            cell = table[(i + 1, j)]
            cell.set_facecolor(colors_map.get(model.lower(), '#f8f9fa'))
    
    plt.title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=20)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(img_str)
    
    return img_str
