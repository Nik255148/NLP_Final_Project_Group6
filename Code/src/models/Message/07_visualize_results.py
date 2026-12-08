"""Compare saved SMS classification results without loading any models."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

if __package__:
    from . import config
else:
    import config

TEST_DIR = config.METRICS_DIR / 'test'
FIGURE_DIR = config.FIGURES_DIR / 'comparison'
MODELS = {
    'logreg': ('TF-IDF + Logistic Regression', 'TF-IDF + LR'),
    'bilstm': ('BiLSTM + Attention', 'BiLSTM'),
    'bilstm_glove': ('BiLSTM + GloVe + Attention', 'BiLSTM + GloVe'),
    'bert': ('BERT', 'BERT'),
}


def save_plot(data, filename, title, ylabel, scores=True):
    ax = data.plot.bar(figsize=(11, 6), rot=0, width=0.78)
    ax.set(title=title, ylabel=ylabel, xlabel='')
    if scores:
        ax.set_ylim(0, 1.13)
    else:
        ax.set_ylim(0, max(1, data.max().max() * 1.25))
    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.3f' if scores else '%.0f', padding=3, fontsize=9)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.09),
              ncol=len(data.columns), frameon=False)
    ax.grid(axis='x', visible=False)
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, dpi=config.FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {filename}')


def main():
    results = pd.read_csv(TEST_DIR / 'all_models_comparison.csv').set_index('model')
    names = [name for name, short in MODELS.values()]
    short_names = [short for name, short in MODELS.values()]
    results = results.loc[names].copy()
    results.index = short_names

    validation_f1 = {}
    class_f1 = {}
    for slug, (_, short) in MODELS.items():
        validation = pd.read_csv(config.METRICS_DIR / slug / 'validation_metrics.csv')
        classes = pd.read_csv(TEST_DIR / slug / 'class_metrics.csv').set_index('label')
        if len(validation) != 1 or not classes.index.is_unique:
            raise ValueError(f'Unexpected metrics format for {slug}')
        validation_f1[short] = validation['macro_f1'].iloc[0]
        class_f1[short] = classes.loc[config.LABELS, 'f1-score']

    split_scores = pd.DataFrame({'Validation': pd.Series(validation_f1),
                                 'Test': results['macro_f1']}).loc[short_names]
    class_scores = pd.DataFrame(class_f1)
    class_scores.index = class_scores.index.str.capitalize()
    overall = results[['accuracy', 'macro_f1', 'weighted_f1']].rename(columns={
        'accuracy': 'Accuracy', 'macro_f1': 'Macro-F1', 'weighted_f1': 'Weighted-F1'})
    safety = results[['false_safe_count', 'false_alarm_count']].rename(columns={
        'false_safe_count': 'False-safe', 'false_alarm_count': 'False alarm'})

    for data in (overall, split_scores, class_scores):
        if data.isna().any().any() or not ((data >= 0) & (data <= 1)).all().all():
            raise ValueError('Missing or invalid metric values.')
    if safety.isna().any().any() or (safety < 0).any().any():
        raise ValueError('Missing or invalid safety counts.')

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid', palette='colorblind')
    save_plot(overall, '01_test_performance.png', 'SMS classification: test performance', 'Score')
    save_plot(split_scores, '02_validation_vs_test.png', 'Validation vs. test Macro-F1', 'Macro-F1')
    save_plot(class_scores, '03_class_f1_comparison.png', 'Test F1-score by class', 'F1-score')
    save_plot(safety, '04_safety_comparison.png', 'Test false-safe and false-alarm predictions',
              'Number of messages', scores=False)
    print(f'\nFigures: {FIGURE_DIR}')
    print('No models loaded or retrained.')


if __name__ == '__main__':
    main()
