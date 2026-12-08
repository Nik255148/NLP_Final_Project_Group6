"""Explain selected email test predictions with LIME (email version of 01_sms_lime.py).

Selects 2 correctly and 2 wrongly predicted test emails per class (seed 42) among emails
the model reads in full, explains each prediction with LIME (2,000 perturbed samples,
top 10 words), and saves a bar chart per email.

Outputs (results/email/...):
  metrics/explainability/lime/selected_examples.csv   the emails explained (used by SHAP too)
  metrics/explainability/lime/lime_summary.csv        prediction, confidence, local R², time
  metrics/explainability/lime/lime_features.csv       top-10 word weights per email
  figures/explainability/lime/sample_<id>.png

Run:  python Code/src/explainability/04_email_lime.py              (DistilBERT, default)
      python Code/src/explainability/04_email_lime.py --model logreg   (TF-IDF + LR)
"""
import argparse
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from lime.lime_text import LimeTextExplainer

import email_xai_common as C

NUM_SAMPLES = 2000
NUM_FEATURES = 10


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='bert', help='bert (default), bert_aug, logreg, glove, ...')
    model = ap.parse_args().model
    metrics, figures = C.dirs('lime', model)

    test = C.load_test()
    C.proba(['Model warmup'], model)                     # load model before timing
    examples = C.select_examples(test, model)
    examples.to_csv(metrics / 'selected_examples.csv', index=False)
    print(f'Explaining {len(examples)} emails with LIME ({model})')

    summaries, features = [], []
    for row in examples.itertuples(index=False):
        text = str(test.loc[row.sample_id, 'text'])
        scores = C.proba([text], model)[0]
        target = int(scores.argmax())
        label = C.LABELS[target]
        if label != row.predicted_label:
            raise ValueError(f'Prediction changed for sample {row.sample_id}.')
        explainer = LimeTextExplainer(class_names=C.LABELS, random_state=C.SEED)
        start = perf_counter()
        explanation = explainer.explain_instance(
            text, lambda texts: C.proba(texts, model), labels=(target,),
            num_features=NUM_FEATURES, num_samples=NUM_SAMPLES)
        elapsed = perf_counter() - start
        weights = explanation.as_list(label=target)
        summaries.append(dict(sample_id=row.sample_id, true_label=row.true_label,
                              predicted_label=label, confidence=float(scores[target]),
                              source_dataset=row.source_dataset,
                              local_r2=float(explanation.score), seconds=elapsed))
        for word, weight in weights:
            features.append(dict(sample_id=row.sample_id, target_label=label,
                                 feature=word, weight=weight))

        fig, ax = plt.subplots(figsize=(8, 5))
        words, values = zip(*reversed(weights)) if weights else ([], [])
        ax.barh(words, values, color=['#16856b' if v >= 0 else '#c45536' for v in values])
        ax.axvline(0, color='gray', linewidth=1)
        ax.set_xlabel(f'Local LIME weight (towards "{label}")')
        ax.set_title(f'Email {row.sample_id} (true: {row.true_label}): '
                     f'{model} predicts {label} ({scores[target]:.0%})')
        fig.tight_layout()
        fig.savefig(figures / f'sample_{row.sample_id}.png', dpi=C.FIGURE_DPI)
        plt.close(fig)
        print(f'  email {row.sample_id}: true {row.true_label:14s} pred {label:14s} '
              f'R²={explanation.score:.3f}  {elapsed:.1f}s', flush=True)

    pd.DataFrame(summaries).to_csv(metrics / 'lime_summary.csv', index=False)
    pd.DataFrame(features).to_csv(metrics / 'lime_features.csv', index=False)
    print(f'Metrics: {metrics}\nFigures: {figures}')


if __name__ == '__main__':
    main()
