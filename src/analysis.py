import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import logging
from pathlib import Path
from scorer import model

logger = logging.getLogger(__name__)

def save_top_features(output_dir, feature_names, top_n=5):
    imp = model.get_feature_importance()
    idx = np.argsort(imp)[::-1][:top_n]
    top = {feature_names[i]: float(imp[i]) for i in idx}
    out = Path(output_dir) / 'feature_importances.json'
    with open(out, 'w') as f:
        json.dump(top, f, indent=2)
    logger.info(f'Feature importances saved to {out}')

def save_density_plot(output_dir, predictions):
    plt.figure(figsize=(8,5))
    sns.kdeplot(predictions, fill=True, color='blue')
    plt.xlabel('Predicted probability')
    plt.ylabel('Density')
    plt.grid(alpha=0.3)
    out = Path(output_dir) / 'prediction_density.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f'Density plot saved to {out}')