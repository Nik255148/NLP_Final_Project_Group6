import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

if __package__:
    from . import config
else:
    import config

C_VALUES = [0.01, 0.1, 1, 5, 10, 20]
METRICS_DIR = config.METRICS_DIR / 'logreg'
FIGURES_DIR = config.FIGURES_DIR / 'logreg'


def main():
    for folder in [config.MODEL_DIR, METRICS_DIR, FIGURES_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(config.TRAIN_PATH)
    val = pd.read_csv(config.VAL_PATH)
    X_train, y_train = train['text'].fillna(''), train['label']
    X_val, y_val = val['text'].fillna(''), val['label']
    print(f'Training samples: {len(train):,}')
    print(f'Validation samples: {len(val):,}')

    model = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                                  min_df=2, max_features=30000, sublinear_tf=True)),
        ('classifier', LogisticRegression(max_iter=2000, class_weight='balanced',
                                          random_state=config.SEED))
    ])

    results = []
    for c in C_VALUES:
        model.set_params(classifier__C=c)
        model.fit(X_train, y_train)
        score = f1_score(y_val, model.predict(X_val), labels=config.LABELS,
                         average='macro', zero_division=0)
        results.append({'C': c, 'macro_f1': score})
        print(f'C = {c:<6} | Macro-F1 = {score:.4f}')

    tuning = pd.DataFrame(results)
    best = tuning.loc[tuning['macro_f1'].idxmax()]
    best_c = float(best['C'])
    model.set_params(classifier__C=best_c)
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    metrics = pd.DataFrame([{
        'model': 'TF-IDF + Logistic Regression', 'best_c': best_c,
        'accuracy': accuracy_score(y_val, predictions),
        'macro_f1': f1_score(y_val, predictions, labels=config.LABELS, average='macro', zero_division=0),
        'weighted_f1': f1_score(y_val, predictions, labels=config.LABELS, average='weighted', zero_division=0)
    }])
    report = classification_report(y_val, predictions, labels=config.LABELS,
                                   output_dict=True, zero_division=0)
    classes = pd.DataFrame(report).T.loc[config.LABELS].copy()
    classes.index.name = 'label'
    classes['support'] = classes['support'].astype(int)
    cm = pd.DataFrame(confusion_matrix(y_val, predictions, labels=config.LABELS),
                      index=config.LABELS, columns=config.LABELS)
    cm.index.name, cm.columns.name = 'actual', 'predicted'
    tuning.to_csv(METRICS_DIR / 'hyperparameter_results.csv', index=False)
    metrics.to_csv(METRICS_DIR / 'validation_metrics.csv', index=False)
    classes.to_csv(METRICS_DIR / 'class_metrics.csv')
    cm.to_csv(METRICS_DIR / 'confusion_matrix.csv')
    joblib.dump(model, config.LOGREG_PATH)

    sns.set_theme(style='whitegrid')
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set(title='Logistic Regression - Validation Confusion Matrix',
           xlabel='Predicted Label', ylabel='Actual Label')
    fig.savefig(FIGURES_DIR / 'confusion_matrix.png', dpi=config.FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tuning['C'], tuning['macro_f1'], marker='o')
    ax.scatter(best_c, best['macro_f1'], color='red', label=f'Best C = {best_c:g}')
    ax.set(xscale='log', xlabel='C', ylabel='Validation Macro-F1', title='Hyperparameter Tuning')
    ax.set_xticks(C_VALUES, labels=[str(c) for c in C_VALUES])
    ax.legend()
    fig.savefig(FIGURES_DIR / 'hyperparameter_comparison.png', dpi=config.FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)

    ax = classes[['precision', 'recall', 'f1-score']].plot.bar(figsize=(9, 5), rot=0)
    ax.set(title='Logistic Regression - Class-Level Performance', ylabel='Score', ylim=(0, 1.05))
    ax.figure.savefig(FIGURES_DIR / 'class_metrics.png', dpi=config.FIGURE_DPI, bbox_inches='tight')
    plt.close(ax.figure)
    print(metrics.to_string(index=False))
    print(classes.round(4))
    print(cm)
    print(f'Model saved to: {config.LOGREG_PATH}')
    print(f'Metrics: {METRICS_DIR}\nFigures: {FIGURES_DIR}')


if __name__ == '__main__':
    main()
