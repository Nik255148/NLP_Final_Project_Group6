"""Compare the saved email LIME and SHAP explanations (email version of
03_compare_explanations.py). No model is loaded. Run 04 and 05 first.

Per email: top-5 words by each method, overlap (Jaccard), sign agreement, run time,
LIME local R², SHAP additivity residual -- same as SMS.

Email-specific extras:
  * source_clue_share: share of each method's top-5 words that identify a source corpus
    (enron, houston, ...) rather than scam language -> do explanations rely on dataset artifacts?
  * class_top_words.csv / class_top_words.png: words with the largest total SHAP weight
    per predicted class, across all explained emails (a global view for the report).

Outputs (results/email/...):
  metrics/explainability/comparison/explanation_comparison.csv, comparison_summary.csv,
  class_top_words.csv
  figures/explainability/comparison/feature_agreement.png, execution_time.png,
  class_top_words.png, sample_<id>.png (LIME and SHAP side by side)

Run:  python Code/src/explainability/06_email_compare_explanations.py [--model bert]
"""
import argparse
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import email_xai_common as C

TOP_K = 5


def word_weights(frame, k=TOP_K):
    # Compare whole alphanumeric words only (word pieces like '##ing' are skipped), as for SMS.
    weights = {}
    for row in frame.itertuples(index=False):
        word = str(row.feature).strip().lower()
        if not re.fullmatch(r'[a-z0-9]+', word):
            continue
        weights[word] = weights.get(word, 0.0) + float(row.weight)
    ranked = sorted(((w, v) for w, v in weights.items() if v != 0),
                    key=lambda item: (-abs(item[1]), item[0]))
    return dict(ranked[:k]) if k else dict(ranked)


def clue_share(words):
    return float(np.mean([w in C.SOURCE_CLUES for w in words])) if words else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='bert')
    model = ap.parse_args().model
    lime_dir, lime_fig = C.dirs('lime', model)
    shap_dir, shap_fig = C.dirs('shap', model)
    out, figures = C.dirs('comparison', model)

    lime = pd.read_csv(lime_dir / 'lime_summary.csv')
    shap = pd.read_csv(shap_dir / 'shap_summary.csv')
    lf = pd.read_csv(lime_dir / 'lime_features.csv', keep_default_na=False)
    sf = pd.read_csv(shap_dir / 'shap_features.csv', keep_default_na=False)
    keys = ['sample_id', 'true_label', 'predicted_label']
    paired = lime.merge(shap.drop(columns=['source_dataset'], errors='ignore'), on=keys,
                        suffixes=('_lime', '_shap'), validate='one_to_one')
    if len(paired) != len(lime) or len(paired) != len(shap) or paired.empty:
        raise ValueError('LIME and SHAP samples or target labels differ.')
    if not np.allclose(paired.confidence_lime, paired.confidence_shap, atol=1e-5):
        raise ValueError('Saved prediction scores differ.')

    rows = []
    for row in paired.itertuples(index=False):
        a = word_weights(lf[(lf.sample_id == row.sample_id) & (lf.target_label == row.predicted_label)])
        b = word_weights(sf[(sf.sample_id == row.sample_id) & (sf.target_label == row.predicted_label)])
        common, union = a.keys() & b.keys(), a.keys() | b.keys()
        rows.append(dict(
            sample_id=row.sample_id, true_label=row.true_label,
            predicted_label=row.predicted_label, correct=row.true_label == row.predicted_label,
            source_dataset=getattr(row, 'source_dataset', ''),
            lime_top=' | '.join(a), shap_top=' | '.join(b),
            common_features=' | '.join(sorted(common)), overlap_count=len(common),
            jaccard=len(common) / len(union) if union else np.nan,
            sign_agreement=(np.mean([np.sign(a[w]) == np.sign(b[w]) for w in common])
                            if common else np.nan),
            lime_source_clue_share=clue_share(list(a)), shap_source_clue_share=clue_share(list(b)),
            lime_seconds=row.seconds_lime, shap_seconds=row.seconds_shap,
            lime_local_r2=row.local_r2, shap_residual=row.additivity_residual))
    results = pd.DataFrame(rows)
    results.to_csv(out / 'explanation_comparison.csv', index=False)
    summary = results[['jaccard', 'sign_agreement', 'lime_source_clue_share',
                       'shap_source_clue_share', 'lime_seconds', 'shap_seconds',
                       'lime_local_r2']].agg(['mean', 'median', 'count'])
    summary.to_csv(out / 'comparison_summary.csv')

    for columns, title, filename in [
            (['jaccard', 'sign_agreement'], 'Top-5 word agreement, LIME vs SHAP', 'feature_agreement.png'),
            (['lime_seconds', 'shap_seconds'], 'Explanation time (seconds)', 'execution_time.png')]:
        ax = results.set_index('sample_id')[columns].plot.bar(figsize=(11, 5), rot=45)
        ax.set_title(f'{title} ({model}, email)')
        ax.set_xlabel('Test email ID')
        if columns[0] == 'jaccard':
            ax.set_ylim(0, 1.05)
        ax.figure.tight_layout()
        ax.figure.savefig(figures / filename, dpi=C.FIGURE_DPI)
        plt.close(ax.figure)

    # Global view: words with the largest total SHAP weight towards each predicted class
    class_rows = []
    for label in C.LABELS:
        frame = sf[sf.target_label == label]
        for word, weight in word_weights(frame, k=10).items():
            class_rows.append(dict(predicted_label=label, word=word, total_shap=weight,
                                   source_clue=word in C.SOURCE_CLUES))
    class_top = pd.DataFrame(class_rows)
    class_top.to_csv(out / 'class_top_words.csv', index=False)
    present = [l for l in C.LABELS if l in set(class_top.get('predicted_label', []))]
    if present:
        fig, axes = plt.subplots(1, len(present), figsize=(4.2 * len(present), 4.5), squeeze=False)
        for ax, label in zip(axes[0], present):
            part = class_top[class_top.predicted_label == label].iloc[::-1]
            ax.barh(part.word, part.total_shap,
                    color=['#8a8a8a' if c else ('#16856b' if v >= 0 else '#c45536')
                           for c, v in zip(part.source_clue, part.total_shap)])
            ax.axvline(0, color='gray', linewidth=1)
            ax.set_title(f'predicted {label}')
        fig.suptitle(f'Words with the largest total SHAP weight per class ({model}, email; '
                     'grey = source clue)')
        fig.tight_layout()
        fig.savefig(figures / 'class_top_words.png', dpi=C.FIGURE_DPI)
        plt.close(fig)

    # LIME and SHAP charts side by side for each email
    for sample_id in results.sample_id:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, (method, fig_dir) in zip(axes, [('lime', lime_fig), ('shap', shap_fig)]):
            ax.imshow(plt.imread(fig_dir / f'sample_{sample_id}.png'))
            ax.set_title(method.upper())
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(figures / f'sample_{sample_id}.png', dpi=C.FIGURE_DPI)
        plt.close(fig)

    print(summary.round(4).to_string())
    print('\nTop SHAP words per predicted class:')
    for label in present:
        part = class_top[class_top.predicted_label == label]
        print(f'  {label:15s} ' + ', '.join(
            f'{w}{"*" if c else ""}' for w, c in zip(part.word, part.source_clue)))
    print('  (* = source clue)')
    print(f'Metrics: {out}\nFigures: {figures}')


if __name__ == '__main__':
    main()
