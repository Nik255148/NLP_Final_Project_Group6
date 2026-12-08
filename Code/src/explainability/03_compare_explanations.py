"""Compare saved LIME and SHAP explanations without loading models."""
import sys
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'models' / 'Message'))
import config

METRICS = config.METRICS_DIR / 'explainability'
FIGURES = config.FIGURES_DIR / 'explainability' / 'comparison'
TOP_K = 5


def word_weights(frame):
    # Compare only whole alphanumeric features; exclude ambiguous subwords.
    weights = {}
    for row in frame.itertuples(index=False):
        word = str(row.feature).strip().lower()
        if not re.fullmatch(r'[a-z0-9]+', word):
            continue
        weights[word] = weights.get(word, 0.0) + float(row.weight)
    return dict(sorted(((w, v) for w, v in weights.items() if v != 0),
                       key=lambda item: (-abs(item[1]), item[0]))[:TOP_K])


def main():
    out = METRICS / 'comparison'
    out.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    lime = pd.read_csv(METRICS / 'lime' / 'lime_summary.csv')
    shap = pd.read_csv(METRICS / 'shap' / 'shap_summary.csv')
    lf = pd.read_csv(METRICS / 'lime' / 'lime_features.csv', keep_default_na=False)
    sf = pd.read_csv(METRICS / 'shap' / 'shap_features.csv', keep_default_na=False)
    keys = ['sample_id', 'true_label', 'predicted_label']
    paired = lime.merge(shap, on=keys, suffixes=('_lime', '_shap'), validate='one_to_one')
    if len(paired) != len(lime) or len(paired) != len(shap) or paired.empty:
        raise ValueError('LIME and SHAP samples or target labels differ.')
    if not np.allclose(paired.confidence_lime, paired.confidence_shap, atol=1e-5):
        raise ValueError('Saved prediction scores differ.')
    rows = []
    for row in paired.itertuples(index=False):
        a = word_weights(lf[(lf.sample_id == row.sample_id) & (lf.target_label == row.predicted_label)])
        b = word_weights(sf[(sf.sample_id == row.sample_id) & (sf.target_label == row.predicted_label)])
        common = a.keys() & b.keys()
        union = a.keys() | b.keys()
        rows.append(dict(sample_id=row.sample_id, true_label=row.true_label,
                         predicted_label=row.predicted_label, lime_top=' | '.join(a),
                         shap_top=' | '.join(b), common_features=' | '.join(sorted(common)),
                         overlap_count=len(common), jaccard=len(common)/len(union) if union else np.nan,
                         sign_agreement=np.mean([np.sign(a[w]) == np.sign(b[w]) for w in common]) if common else np.nan,
                         lime_seconds=row.seconds_lime, shap_seconds=row.seconds_shap,
                         lime_local_r2=row.local_r2, shap_residual=row.additivity_residual))
    results = pd.DataFrame(rows)
    results.to_csv(out / 'explanation_comparison.csv', index=False)
    summary = results[['jaccard', 'sign_agreement', 'lime_seconds', 'shap_seconds']].agg(['mean', 'median', 'count'])
    summary.to_csv(out / 'comparison_summary.csv')
    for columns, title, filename in [(['jaccard', 'sign_agreement'], 'Top-feature agreement', 'feature_agreement.png'),
                                     (['lime_seconds', 'shap_seconds'], 'Explanation time (seconds)', 'execution_time.png')]:
        ax = results.set_index('sample_id')[columns].plot.bar(figsize=(11, 5), rot=45)
        ax.set_title(title)
        ax.set_xlabel('Test sample ID')
        if columns[0] == 'jaccard':
            ax.set_ylim(0, 1.05)
        ax.figure.tight_layout()
        ax.figure.savefig(FIGURES / filename, dpi=config.FIGURE_DPI)
        plt.close(ax.figure)
    # Reuse existing figures, preserving their separate attribution scales.
    for sample_id in results.sample_id:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, method in zip(axes, ['lime', 'shap']):
            path = config.FIGURES_DIR / 'explainability' / method / f'sample_{sample_id}.png'
            ax.imshow(plt.imread(path))
            ax.set_title(method.upper())
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(FIGURES / f'sample_{sample_id}.png', dpi=config.FIGURE_DPI)
        plt.close(fig)
    print(summary.round(4))
    print(f'Metrics: {out}\nFigures: {FIGURES}')


if __name__ == '__main__':
    main()
