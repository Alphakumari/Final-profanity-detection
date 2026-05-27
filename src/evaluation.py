# src/evaluation.py
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences
       


from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score,
    accuracy_score, precision_score, recall_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer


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


class BaselineComparison:
    """
    Run all baseline models and collect results into a
    comparison DataFrame — the core table for your paper.
    """

    def __init__(self):
        self.results = []

    def _record(self, name, y_true, y_pred, y_proba, elapsed_ms):
        self.results.append({
            'Model'          : name,
            'Accuracy'       : round(accuracy_score(y_true, y_pred), 4),
            'F1'             : round(f1_score(y_true, y_pred), 4),
            'Precision'      : round(precision_score(y_true, y_pred), 4),
            'Recall'         : round(recall_score(y_true, y_pred), 4),
            'AUC-ROC'        : round(roc_auc_score(y_true, y_proba), 4),
            'Inference_ms'   : round(elapsed_ms, 2),
        })

    def run_sklearn_baselines(self, X_train_raw, y_train,
                               X_test_raw,  y_test):
        """
        Run TF-IDF + (LogReg, NaiveBayes, SVM) baselines.
        X_train_raw / X_test_raw  = list of raw text strings
        """
        tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2),
                                sublinear_tf=True)
        Xtr = tfidf.fit_transform(X_train_raw)
        Xte = tfidf.transform(X_test_raw)

        baselines = {
            'Logistic Regression' : LogisticRegression(max_iter=500, C=1.0),
            'Naive Bayes'         : MultinomialNB(alpha=0.1),
            'Linear SVM'          : LinearSVC(max_iter=2000),
        }

        for name, clf in baselines.items():
            clf.fit(Xtr, y_train)
            t0   = time.time()
            pred = clf.predict(Xte)
            ms   = (time.time() - t0) / len(X_test_raw) * 1000

            # SVM has no predict_proba by default — use decision_function
            if hasattr(clf, 'predict_proba'):
                proba = clf.predict_proba(Xte)[:, 1]
            else:
                raw   = clf.decision_function(Xte)
                proba = (raw - raw.min()) / (raw.max() - raw.min())

            self._record(name, y_test, pred, proba, ms)
            print(f"{name}: F1={self.results[-1]['F1']:.4f}")

    def run_deep_model(self, name, model, X_test_pad,
                        y_test, threshold=0.5):
        """Record a Keras model result."""
        t0    = time.time()
        proba = model.predict(X_test_pad, verbose=0).flatten()
        ms    = (time.time() - t0) / len(y_test) * 1000
        pred  = (proba >= threshold).astype(int)
        self._record(name, y_test, pred, proba, ms)
        print(f"{name}: F1={self.results[-1]['F1']:.4f}")

    def get_table(self) -> pd.DataFrame:
        df = pd.DataFrame(self.results)
        return df.sort_values('F1', ascending=False).reset_index(drop=True)

    def save_table(self, path='artifacts/comparison_table.csv'):
        self.get_table().to_csv(path, index=False)
        print(f"Comparison table saved → {path}")

class ExplainabilityAnalyzer:
    """
    Use LIME to explain individual predictions.
    Install: pip install lime
    This goes in Section 4 of your paper as 'Qualitative Analysis'.
    """

    def __init__(self, model, tokenizer, max_len=100, threshold=0.5):
        self.model     = model
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.threshold = threshold

    def _predict_fn(self, texts):
        """Wrapper for LIME — takes list of strings, returns probabilities."""
        

        cleaned = [re.sub(r'[^a-z0-9\s]', ' ', t.lower()) for t in texts]
        seqs    = self.tokenizer.texts_to_sequences(cleaned)
        padded  = pad_sequences(seqs, maxlen=self.max_len, padding='post')
        proba   = self.model.predict(padded, verbose=0).flatten()
        return np.column_stack([1 - proba, proba])

    def explain(self, text: str, num_features: int = 10):
        """
        Returns LIME explanation — which words drove the prediction.
        Put the top-feature chart in your paper's Figure 1.
        """
        from lime.lime_text import LimeTextExplainer
        explainer = LimeTextExplainer(class_names=['Clean', 'Profane'])
        exp = explainer.explain_instance(
            text,
            self.predict_fn,
            num_features=num_features,
            num_samples=500
        )
        print(f"\nText: {text}")
        print(f"Prediction: {'Profane' if self._predict_fn([text])[0][1] >= self.threshold else 'Clean'}")
        print("\nTop contributing words:")
        for word, weight in exp.as_list():
            direction = "PROFANE" if weight > 0 else "clean"
            print(f"  {word:20s} → {weight:+.4f}  ({direction})")
        return exp

    def explain_attention(self, text: str):
        """
        Extract attention weights from the BiLSTM model.
        Requires adding a custom attention layer — shows word importance.
        Use this for your paper's heat map visualization.
        """
        
        cleaned = re.sub(r'[^a-z0-9\s]', ' ', text.lower())
        tokens  = cleaned.split()
        seq     = self.tokenizer.texts_to_sequences([cleaned])
        padded  = pad_sequences(seq, maxlen=self.max_len, padding='post')

        # Get intermediate layer outputs
        from tensorflow.keras.models import Model
        try:
            attn_model = Model(
                inputs  = self.model.input,
                outputs = self.model.get_layer('bilstm_1').output
            )
            attn_output = attn_model.predict(padded, verbose=0)
            # Mean across LSTM units to get per-token importance
            importance  = np.mean(np.abs(attn_output[0]), axis=-1)
            importance  = importance[:len(tokens)]
            importance  = importance / importance.sum()

            print(f"\nWord importance scores for: '{text}'")
            for tok, imp in sorted(zip(tokens, importance),
                                   key=lambda x: -x[1])[:10]:
                bar = '█' * int(imp * 100)
                print(f"  {tok:20s} {imp:.4f}  {bar}")
        except Exception as e:
            print(f"Attention extraction failed: {e}")
