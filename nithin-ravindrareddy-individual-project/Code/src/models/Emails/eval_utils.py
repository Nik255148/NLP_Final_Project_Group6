"""Shared evaluation helpers so every model (TF-IDF+LR, BiLSTM, BERT) reports
the same metrics in the same format.

Metrics (as promised in the proposal): per-class precision / recall / F1,
macro-F1, macro PR-AUC (one-vs-rest average precision), confusion matrix.

Usage from any model script:
    from eval_utils import evaluate
    evaluate(y_true, y_pred, y_prob, labels, model_name='email_tfidf_lr',
             results_dir=CODE_DIR / 'results')
y_prob: array of shape (n_samples, n_labels), columns in the order of `labels`.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.preprocessing import label_binarize


def evaluate(y_true, y_pred, y_prob, labels, model_name, results_dir, title=None):
    results_dir = Path(results_dir)
    (results_dir / 'metrics').mkdir(parents=True, exist_ok=True)
    (results_dir / 'figures').mkdir(parents=True, exist_ok=True)

    report = classification_report(y_true, y_pred, labels=labels, digits=4,
                                   output_dict=True, zero_division=0)
    y_bin = label_binarize(y_true, classes=labels)
    if len(labels) == 2:  # label_binarize returns one column for binary tasks
        y_bin = np.hstack([1 - y_bin, y_bin])
    pr_auc = {lab: average_precision_score(y_bin[:, i], y_prob[:, i])
              for i, lab in enumerate(labels)}

    rows = []
    for lab in labels:
        r = report[lab]
        rows.append({'class': lab, 'precision': r['precision'], 'recall': r['recall'],
                     'f1': r['f1-score'], 'pr_auc': pr_auc[lab], 'support': int(r['support'])})
    per_class = pd.DataFrame(rows)
    summary = {
        'model': model_name,
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, labels=labels, average='macro'),
        'weighted_f1': f1_score(y_true, y_pred, labels=labels, average='weighted'),
        'macro_pr_auc': float(np.mean(list(pr_auc.values()))),
        'n_test': int(len(y_true)),
    }

    per_class.to_csv(results_dir / 'metrics' / f'{model_name}_per_class.csv', index=False)
    with open(results_dir / 'metrics' / f'{model_name}_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha='right')
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title(title or f'Confusion matrix: {model_name}')
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(results_dir / 'figures' / f'{model_name}_confusion_matrix.png', dpi=150)
    plt.close(fig)

    print(f'\n=== {model_name} ===')
    print(per_class.round(4).to_string(index=False))
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()})
    return summary, per_class
