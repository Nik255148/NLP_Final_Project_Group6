"""Explain the same BERT predictions selected for LIME using SHAP."""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'models' / 'Message'))
import config
from predict import load_model, predict_proba

METRICS = config.METRICS_DIR / 'explainability' / 'shap'
FIGURES = config.FIGURES_DIR / 'explainability' / 'shap'
MAX_EVALS = 2000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    metrics = METRICS / 'smoke' if args.smoke else METRICS
    figures = FIGURES / 'smoke' if args.smoke else FIGURES
    metrics.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(config.TEST_PATH)
    examples = pd.read_csv(config.METRICS_DIR / 'explainability' / 'lime' / 'selected_examples.csv')
    if args.smoke:
        examples = examples.head(1)
    _, _, (tokenizer, _) = load_model('bert')
    predict_proba(['Model warmup'], 'bert')
    masker = shap.maskers.Text(tokenizer, mask_token=tokenizer.mask_token)
    explainer = shap.Explainer(lambda texts: predict_proba(list(texts), 'bert'),
                               masker, algorithm='partition', output_names=config.LABELS,
                               seed=config.SEED)
    summaries, features = [], []
    for row in examples.itertuples(index=False):
        sample = test.iloc[int(row.sample_id)]
        if sample.label != row.true_label:
            raise ValueError(f'Test label mismatch for sample {row.sample_id}')
        text = str(sample.text)
        scores = predict_proba([text], 'bert')[0]
        target = int(scores.argmax())
        label = config.LABELS[target]
        if label != row.predicted_label:
            raise ValueError(f'Prediction changed for sample {row.sample_id}')
        start = perf_counter()
        explanation = explainer([text], max_evals=MAX_EVALS, batch_size=32, silent=True)[0]
        elapsed = perf_counter() - start
        weights = np.asarray(explanation.values)[:, target]
        tokens = list(explanation.data)
        base = float(explanation.base_values[target])
        residual = float(scores[target] - base - weights.sum())
        summaries.append(dict(sample_id=row.sample_id, true_label=row.true_label,
                              predicted_label=label, confidence=float(scores[target]),
                              base_value=base, attribution_sum=float(weights.sum()),
                              additivity_residual=residual, seconds=elapsed))
        for position, (token, weight) in enumerate(zip(tokens, weights)):
            features.append(dict(sample_id=row.sample_id, target_label=label,
                                 position=position, feature=str(token), weight=float(weight)))
        indices = sorted(range(len(weights)), key=lambda i: abs(weights[i]), reverse=True)[:10][::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        values = weights[indices]
        ax.barh(range(len(indices)), values, color=['#16856b' if v >= 0 else '#c45536' for v in values])
        ax.set_yticks(range(len(indices)), [f'{str(tokens[i]).strip() or "[empty]"} ({i})' for i in indices])
        ax.axvline(0, color='gray', linewidth=1)
        ax.set_xlabel('SHAP contribution to predicted-class probability')
        ax.set_title(f'Sample {row.sample_id}: BERT predicts {label}')
        fig.tight_layout()
        fig.savefig(figures / f'sample_{row.sample_id}.png', dpi=config.FIGURE_DPI)
        plt.close(fig)
        print(f'Sample {row.sample_id}: {label}, residual={residual:.6f}, time={elapsed:.2f}s', flush=True)
    pd.DataFrame(summaries).to_csv(metrics / 'shap_summary.csv', index=False)
    pd.DataFrame(features).to_csv(metrics / 'shap_features.csv', index=False)
    print(f'Metrics: {metrics}\nFigures: {figures}')


if __name__ == '__main__':
    main()
