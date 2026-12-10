"""Explain the same email predictions selected for LIME using SHAP
(email version of 02_sms_shap.py). Run 04_email_lime.py first.

SHAP partition explainer with a text masker: the model's own tokenizer for DistilBERT
(word-piece level, like SMS), whole words for the other models. 2,000 evaluations per email.

Outputs (results/email/...):
  metrics/explainability/shap/shap_summary.csv    base value, attribution sum, additivity check, time
  metrics/explainability/shap/shap_features.csv   contribution of every token
  figures/explainability/shap/sample_<id>.png     top-10 tokens per email

Run:  python Code/src/explainability/05_email_shap.py [--model bert] [--smoke]
"""
import argparse
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

import email_xai_common as C

MAX_EVALS = 2000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='bert')
    ap.add_argument('--smoke', action='store_true', help='explain one email only (quick check)')
    args = ap.parse_args()
    model = args.model
    lime_metrics, _ = C.dirs('lime', model)
    metrics, figures = C.dirs('shap', model)
    if args.smoke:
        metrics, figures = metrics / 'smoke', figures / 'smoke'
        metrics.mkdir(parents=True, exist_ok=True)
        figures.mkdir(parents=True, exist_ok=True)

    test = C.load_test()
    examples = pd.read_csv(lime_metrics / 'selected_examples.csv')
    if args.smoke:
        examples = examples.head(1)

    C.proba(['Model warmup'], model)
    if model.startswith('bert'):
        tokenizer = C.email_predict.load_model(model)[2][0]
        masker = shap.maskers.Text(tokenizer, mask_token=tokenizer.mask_token)
    else:
        masker = shap.maskers.Text(r'\W+')            # whole words for TF-IDF / BiLSTM
    explainer = shap.Explainer(lambda texts: C.proba(list(texts), model), masker,
                               algorithm='partition', output_names=C.LABELS, seed=C.SEED)

    summaries, features = [], []
    for row in examples.itertuples(index=False):
        sample = test.loc[int(row.sample_id)]
        if sample.label != row.true_label:
            raise ValueError(f'Test label mismatch for sample {row.sample_id}')
        text = str(sample.text)
        scores = C.proba([text], model)[0]
        target = int(scores.argmax())
        label = C.LABELS[target]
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
                              source_dataset=row.source_dataset, base_value=base,
                              attribution_sum=float(weights.sum()),
                              additivity_residual=residual, seconds=elapsed))
        for position, (token, weight) in enumerate(zip(tokens, weights)):
            features.append(dict(sample_id=row.sample_id, target_label=label,
                                 position=position, feature=str(token), weight=float(weight)))

        idx = sorted(range(len(weights)), key=lambda i: abs(weights[i]), reverse=True)[:10][::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        values = weights[idx]
        ax.barh(range(len(idx)), values, color=['#16856b' if v >= 0 else '#c45536' for v in values])
        ax.set_yticks(range(len(idx)), [f'{str(tokens[i]).strip() or "[empty]"} ({i})' for i in idx])
        ax.axvline(0, color='gray', linewidth=1)
        ax.set_xlabel(f'SHAP contribution to P({label})')
        ax.set_title(f'Email {row.sample_id} (true: {row.true_label}): '
                     f'{model} predicts {label} ({scores[target]:.0%})')
        fig.tight_layout()
        fig.savefig(figures / f'sample_{row.sample_id}.png', dpi=C.FIGURE_DPI)
        plt.close(fig)
        print(f'  email {row.sample_id}: {label:14s} residual={residual:.6f}  {elapsed:.1f}s',
              flush=True)

    pd.DataFrame(summaries).to_csv(metrics / 'shap_summary.csv', index=False)
    pd.DataFrame(features).to_csv(metrics / 'shap_features.csv', index=False)
    print(f'Metrics: {metrics}\nFigures: {figures}')


if __name__ == '__main__':
    main()
