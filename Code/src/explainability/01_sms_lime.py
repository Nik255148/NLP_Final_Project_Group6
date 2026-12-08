"""Explain selected BERT test predictions with LIME."""
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'models' / 'Message'))
import config
from predict import predict_proba

NUM_SAMPLES = 2000
NUM_FEATURES = 10
EXAMPLES_PER_GROUP = 2
METRICS = config.METRICS_DIR / 'explainability' / 'lime'
FIGURES = config.FIGURES_DIR / 'explainability' / 'lime'


def select_examples():
    test = pd.read_csv(config.TEST_PATH)
    predictions = pd.read_csv(config.METRICS_DIR / 'test' / 'bert' / 'predictions.csv')
    predictions = predictions.sort_values('sample_id').reset_index(drop=True)
    if not np.array_equal(predictions.sample_id, np.arange(len(test))):
        raise ValueError('Prediction IDs do not match the test dataset.')
    if not np.array_equal(predictions.true_label, test.label):
        raise ValueError('Test labels do not match saved predictions.')
    predictions['correct'] = predictions.true_label == predictions.predicted_label
    selected = []
    for label in config.LABELS:
        for correct in (True, False):
            group = predictions[(predictions.true_label == label) & (predictions.correct == correct)]
            selected.append(group.sample(n=min(EXAMPLES_PER_GROUP, len(group)), random_state=config.SEED))
    return test, pd.concat(selected, ignore_index=True)


def main():
    METRICS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    test, examples = select_examples()
    examples[['sample_id', 'true_label', 'predicted_label', 'correct']].to_csv(
        METRICS / 'selected_examples.csv', index=False)
    # Warm up the cached model before measuring explanation time.
    predict_proba(['Model warmup'], 'bert')
    summaries, features = [], []
    for row in examples.itertuples(index=False):
        text = str(test.iloc[row.sample_id].text)
        scores = predict_proba([text], 'bert')[0]
        target = int(scores.argmax())
        label = config.LABELS[target]
        if label != row.predicted_label:
            raise ValueError(f'Prediction changed for sample {row.sample_id}.')
        explainer = LimeTextExplainer(class_names=config.LABELS, random_state=config.SEED)
        start = perf_counter()
        explanation = explainer.explain_instance(
            text, lambda texts: predict_proba(texts, 'bert'), labels=(target,),
            num_features=NUM_FEATURES, num_samples=NUM_SAMPLES)
        elapsed = perf_counter() - start
        weights = explanation.as_list(label=target)
        summaries.append(dict(sample_id=row.sample_id, true_label=row.true_label,
                              predicted_label=label, confidence=float(scores[target]),
                              local_r2=float(explanation.score), seconds=elapsed))
        for word, weight in weights:
            features.append(dict(sample_id=row.sample_id, target_label=label,
                                 feature=word, weight=weight))
        fig, ax = plt.subplots(figsize=(8, 5))
        words, values = zip(*reversed(weights)) if weights else ([], [])
        ax.barh(words, values, color=['#16856b' if v >= 0 else '#c45536' for v in values])
        ax.axvline(0, color='gray', linewidth=1)
        ax.set_xlabel('Local LIME weight')
        ax.set_title(f'Sample {row.sample_id}: BERT predicts {label}')
        fig.tight_layout()
        fig.savefig(FIGURES / f'sample_{row.sample_id}.png', dpi=config.FIGURE_DPI)
        plt.close(fig)
        print(f'Sample {row.sample_id}: {label}, local R²={explanation.score:.3f}')
    pd.DataFrame(summaries).to_csv(METRICS / 'lime_summary.csv', index=False)
    pd.DataFrame(features).to_csv(METRICS / 'lime_features.csv', index=False)
    print(f'Metrics: {METRICS}\nFigures: {FIGURES}')


if __name__ == '__main__':
    main()
