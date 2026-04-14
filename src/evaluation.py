# src/evaluation.py
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score, accuracy_score
)


class ModelEvaluator:
    """
    Evaluation (from your whiteboard):
    (1) Intrinsic  → accuracy, F1, precision, recall
    (2) Extrinsic  → downstream real-world performance
    """

    def __init__(self, model, threshold: float = 0.5):
        self.model     = model
        self.threshold = threshold

    def predict_proba(self, X):
        return self.model.predict(X, verbose=0).flatten()

    def intrinsic_eval(self, X_test, y_test) -> dict:
        y_proba = self.predict_proba(X_test)
        y_pred  = (y_proba >= self.threshold).astype(int)

        metrics = {
            'accuracy' : round(accuracy_score(y_test, y_pred), 4),
            'f1'       : round(f1_score(y_test, y_pred), 4),
            'auc_roc'  : round(roc_auc_score(y_test, y_proba), 4),
            'report'   : classification_report(
                             y_test, y_pred,
                             target_names=['Clean', 'Profane'])
        }
        print("=" * 52)
        print("           INTRINSIC EVALUATION")
        print("=" * 52)
        for k, v in metrics.items():
            if k != 'report':
                print(f"  {k.upper():<12}: {v}")
        print("\n" + metrics['report'])
        return metrics

    def tune_threshold(self, X_val, y_val) -> float:
        y_proba    = self.predict_proba(X_val)
        thresholds = np.arange(0.1, 0.9, 0.05)
        f1_scores  = [f1_score(y_val, (y_proba >= t).astype(int))
                      for t in thresholds]
        best_t = float(thresholds[np.argmax(f1_scores)])
        print(f"Best threshold: {best_t:.2f}  →  "
              f"F1: {max(f1_scores):.4f}")
        self.threshold = best_t
        return best_t

    def save_plots(self, X_test, y_test,
                   out_dir: str = 'artifacts') -> None:
        os.makedirs(out_dir, exist_ok=True)
        y_proba = self.predict_proba(X_test)
        y_pred  = (y_proba >= self.threshold).astype(int)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                    xticklabels=['Clean', 'Profane'],
                    yticklabels=['Clean', 'Profane'], ax=axes[0])
        axes[0].set_title('Confusion Matrix', fontweight='bold')
        axes[0].set_ylabel('Actual')
        axes[0].set_xlabel('Predicted')

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        axes[1].plot(fpr, tpr, color='#e74c3c', lw=2,
                     label=f'AUC = {auc_val:.3f}')
        axes[1].plot([0, 1], [0, 1], '--', color='gray')
        axes[1].set_title('ROC Curve', fontweight='bold')
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(out_dir, 'evaluation_plots.png')
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Evaluation plots saved → {path}")