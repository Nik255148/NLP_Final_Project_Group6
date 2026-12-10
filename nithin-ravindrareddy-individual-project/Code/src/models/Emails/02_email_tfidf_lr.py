"""FinBuddy email baseline: TF-IDF + Logistic Regression (4 classes).

Input:  Code/data/processed/email_{train,validation,test}.csv  (from 05_clean_split_email.py)
Output: Code/models/email_tfidf_logreg.joblib       (saved pipeline, for the Streamlit app)
        Code/results/metrics/email_tfidf_lr_*       (metrics, tuning log, top words)
        Code/results/figures/email_tfidf_lr_*       (confusion matrices)

Like the SMS baseline, results are reported on the VALIDATION set by default.
The test set is used only once, after the team freezes all models:
    python Code/src/models/email_tfidf_lr.py --final

Steps
  1. Hyperparameter search on the VALIDATION set: C (regularisation strength)
     and n-gram range. TF-IDF is fit on train only (no leakage).
  2. Refit the best setting on train, save it, evaluate on validation
     (or on test with --final).
  3. Top-weighted words per class (quick interpretability / source-artifact check).
  4. Cross-source test for ham/spam: train on TREC_05 only, test on SpamAssassin
     emails the model never saw. Shows whether it generalises to a new source.

Run:  python Code/src/models/email_tfidf_lr.py [--final] [--augmented]

--augmented trains on email_train_aug.csv (from 07_augment_email_train.py:
scam emails with normal text added, to resist the benign-text attack).
Outputs then get an '_aug' suffix, so the original results are kept.
"""
from pathlib import Path
import argparse
import gc
import sys
import time

import joblib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_utils import evaluate  # noqa: E402

CODE_DIR = next(p for p in Path(__file__).resolve().parents if p.name == 'Code')  # works at any folder depth
SPLIT_DIR = CODE_DIR / 'data' / 'processed'
MODEL_DIR = CODE_DIR / 'models'
RESULTS = CODE_DIR / 'results'
LABELS = ['ham', 'spam', 'phishing', 'financial_scam']
SEED = 42
MAX_CHARS = 10_000   # keep the first 10k characters (~1,500 words); 1% of emails are
                     # far longer (max 464k chars) and only cost memory

GRID = [{'ngram_range': ng, 'C': c} for ng in [(1, 1), (1, 2)] for c in [0.5, 2.0, 8.0]]


def load(name):
    df = pd.read_csv(SPLIT_DIR / f'email_{name}.csv', encoding='utf-8-sig',
                     keep_default_na=False)
    df['text'] = df['text'].str[:MAX_CHARS]
    return df


def make_vectorizer(ngram_range):
    # sublinear_tf dampens very long emails; max_features keeps memory reasonable
    return TfidfVectorizer(ngram_range=ngram_range, min_df=3, max_df=0.9,
                           sublinear_tf=True, max_features=100_000,
                           strip_accents='unicode', lowercase=True,
                           dtype=np.float32)  # float32 halves memory use


def make_model(C):
    # class_weight='balanced' because phishing + financial_scam are only ~7%
    # liblinear (one-vs-rest) is much faster than saga on 50k sparse documents
    # (newer scikit-learn needs the explicit OneVsRestClassifier wrapper)
    return OneVsRestClassifier(LogisticRegression(
        C=C, max_iter=2000, class_weight='balanced', solver='liblinear',
        random_state=SEED))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true',
                    help='evaluate on the held-out TEST set (only once, at the end)')
    ap.add_argument('--augmented', action='store_true',
                    help='train on email_train_aug.csv (adversarial augmentation)')
    args = ap.parse_args()
    final = args.final
    aug = '_aug' if args.augmented else ''
    train = load('train_aug' if args.augmented else 'train')
    val, test = load('validation'), load('test')
    print(f'train {len(train):,} | validation {len(val):,} | test {len(test):,}')

    # 1. Hyperparameter search on validation set
    log = []
    cache = {}
    for params in GRID:
        t = time.time()
        ng = params['ngram_range']
        if ng not in cache:  # fit TF-IDF once per n-gram setting (train only)
            cache.clear()    # keep only one feature matrix in memory at a time
            gc.collect()
            vec = make_vectorizer(ng)
            cache[ng] = (vec.fit_transform(train['text']), vec.transform(val['text']))
        Xtr, Xva = cache[ng]
        clf = make_model(params['C']).fit(Xtr, train['label'])
        f1 = f1_score(val['label'], clf.predict(Xva), labels=LABELS, average='macro')
        log.append({'ngram_range': str(params['ngram_range']), 'C': params['C'],
                    'val_macro_f1': f1, 'seconds': round(time.time() - t, 1)})
        print(f'  {params} -> val macro-F1 {f1:.4f} ({log[-1]["seconds"]}s)')
    log = pd.DataFrame(log).sort_values('val_macro_f1', ascending=False)
    (RESULTS / 'metrics').mkdir(parents=True, exist_ok=True)
    log.to_csv(RESULTS / 'metrics' / f'email_tfidf_lr{aug}_tuning.csv', index=False)
    best = log.iloc[0]
    best_ng = tuple(int(x) for x in best['ngram_range'].strip('()').split(','))
    cache.clear()
    gc.collect()
    print(f'Best: ngram_range={best_ng}, C={best["C"]}')

    # 2. Refit best model on train, save it, evaluate on validation (or test with --final)
    vec = make_vectorizer(best_ng)
    Xtr = vec.fit_transform(train['text'])
    clf = make_model(best['C']).fit(Xtr, train['label'])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(Pipeline([('tfidf', vec), ('classifier', clf)]),
                MODEL_DIR / f'email_tfidf_logreg{aug}.joblib')
    print(f'Saved model: {MODEL_DIR / f"email_tfidf_logreg{aug}.joblib"}')

    split_name = 'test' if final else 'validation'
    test = test if final else val          # 'test' below = the split being evaluated
    name = f'email_tfidf_lr{aug}' + ('_TEST' if final else '_val')
    Xte = vec.transform(test['text'])
    prob = clf.predict_proba(Xte)[:, [list(clf.classes_).index(l) for l in LABELS]]
    pred = clf.predict(Xte)
    evaluate(test['label'], pred, prob, LABELS, name, RESULTS,
             title=f'Email TF-IDF + LR{" (augmented)" if aug else ""} ({split_name} set)')
    pd.DataFrame({'text': test['text'].str[:300], 'true': test['label'], 'pred': pred,
                  'source_dataset': test['source_dataset']}).to_csv(
        RESULTS / 'metrics' / f'{name}_predictions.csv', index=False)

    # Error breakdown by source (useful for the report)
    by_src = (pd.DataFrame({'src': test['source_dataset'], 'ok': pred == test['label']})
              .groupby('src')['ok'].agg(['mean', 'size'])
              .rename(columns={'mean': 'accuracy', 'size': 'n'}))
    print(f'\n{split_name} accuracy by source:\n' + by_src.round(4).to_string())

    # 3. Top words per class
    vocab = np.array(vec.get_feature_names_out())
    coef = np.vstack([est.coef_[0] for est in clf.estimators_])  # one row per class
    top = []
    for i, lab in enumerate(clf.classes_):
        for rank, j in enumerate(np.argsort(coef[i])[::-1][:20], 1):
            top.append({'class': lab, 'rank': rank, 'feature': vocab[j],
                        'weight': coef[i, j]})
    top = pd.DataFrame(top)
    top.to_csv(RESULTS / 'metrics' / f'email_tfidf_lr{aug}_top_features.csv', index=False)
    for lab in LABELS:
        print(f'Top words {lab:15s}: ' + ', '.join(top[top['class'] == lab]['feature'][:12]))

    # 4. Cross-source generalisation for ham/spam
    is_aug = (train['augmented'].astype(str) == 'True') if 'augmented' in train else False
    tr = train[(train['source_dataset'] == 'TREC_05') & ~is_aug]
    te = test[(test['source_dataset'] == 'SpamAssassin')]   # validation unless --final
    vec2 = make_vectorizer(best_ng)
    clf2 = make_model(best['C']).fit(vec2.fit_transform(tr['text']), tr['label'])
    X2 = vec2.transform(te['text'])
    order = [list(clf2.classes_).index(l) for l in ['ham', 'spam']]
    evaluate(te['label'], clf2.predict(X2), clf2.predict_proba(X2)[:, order],
             ['ham', 'spam'], name + '_cross_source', RESULTS,
             title='Train TREC_05 -> test SpamAssassin')


if __name__ == '__main__':
    main()
