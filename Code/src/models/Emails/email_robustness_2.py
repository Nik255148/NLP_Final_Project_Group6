"""FinBuddy email robustness test: do the models still catch scams when the
scammer changes the wording?

No retraining. The saved models are loaded and evaluated on modified copies of
the VALIDATION emails (or TEST with --final). Only spam / phishing /
financial_scam emails are modified; ham emails stay unchanged, so the test
measures "can a scammer slip past the filter".

Perturbations (fixed random seed, so every model sees the same texts):
  original        no change (reference)
  leetspeak       30% of words (4+ letters): one letter swapped for a look-alike
                  (account -> acc0unt, paypal -> p@ypal, bank -> b4nk)
  typos           20% of words (4+ letters): two letters swapped or one dropped
  split_keywords  known scam words broken up (click -> c-l-i-c-k, bank -> b a n k)
  benign_prefix   ~40 words of normal (ham) email text put at the START
                  ("good word" attack; at the start so the BiLSTM also sees it).
                  The text comes only from the "attack pool" of train ham, which
                  07_augment_email_train.py never uses, so augmented models are
                  never trained on the attack text itself.
  leet+typos      leetspeak and typos together

Metrics per model and perturbation
  caught_rate     share of spam/phishing/financial_scam emails predicted as
                  ANY non-ham class (the user is still warned)
  recall_<class>  share predicted as exactly the right class
  macro_f1        macro-F1 on the whole set (ham unchanged + modified scams)

Inputs : Code/data/processed/email_{validation|test}.csv, email_train.csv (ham text)
         Code/models/email_tfidf_logreg.joblib
         Code/models/email_bilstm_glove.pt and/or email_bilstm.pt
         (+ email_tfidf_logreg_aug.joblib / email_bilstm_glove_aug.pt if they exist)
Outputs: Code/results/metrics/email_robustness_<split>.csv
         Code/results/metrics/email_robustness_examples.csv
         Code/results/figures/email_robustness_<split>.png
         Code/data/processed/email_<split>_robust_<perturbation>.csv
           (the exact modified texts, so BERT can be tested on the same emails)

Run (after email_tfidf_lr.py and email_bilstm*.py):
    python Code/src/models/email_robustness.py            # validation set
    python Code/src/models/email_robustness.py --final    # test set, at the end
"""
from pathlib import Path
import argparse
import random
import re
import sys

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import email_bilstm as bl  # noqa: E402  (tokenizer + model class)

CODE_DIR = next(p for p in Path(__file__).resolve().parents if p.name == 'Code')  # works at any folder depth
DATA_DIR = CODE_DIR / 'data' / 'processed'
MODEL_DIR = CODE_DIR / 'models'
RESULTS = CODE_DIR / 'results'
LABELS = ['ham', 'spam', 'phishing', 'financial_scam']
SCAM = ['spam', 'phishing', 'financial_scam']
SEED = 42

LEET = {'a': ['@', '4'], 'e': ['3'], 'i': ['1', '!'], 'o': ['0'], 's': ['$', '5'],
        't': ['7'], 'l': ['1']}
SCAM_WORDS = {
    'account', 'bank', 'verify', 'verification', 'password', 'login', 'click', 'link',
    'confirm', 'update', 'security', 'suspended', 'urgent', 'immediately', 'payment',
    'credit', 'card', 'money', 'transfer', 'fund', 'funds', 'million', 'usd', 'dollars',
    'business', 'proposal', 'beneficiary', 'inheritance', 'offer', 'free', 'winner',
    'won', 'prize', 'lottery', 'claim', 'cash', 'loan', 'investment', 'paypal',
    'remove', 'unsubscribe', 'viagra', 'cialis', 'pills', 'discount', 'deal', 'order'}
WORD_RE = re.compile(r'[A-Za-z]{4,}')


def _skip(text, m):
    # never touch placeholder tokens such as <URL> or <NUM>
    return text[max(0, m.start() - 1):m.start()] == '<'


def leetspeak(text, rng, p=0.30):
    def sub(m):
        w = m.group(0)
        if _skip(text, m) or rng.random() > p:
            return w
        spots = [i for i, c in enumerate(w) if c.lower() in LEET]
        if not spots:
            return w
        i = rng.choice(spots)
        return w[:i] + rng.choice(LEET[w[i].lower()]) + w[i + 1:]
    return WORD_RE.sub(sub, text)


def typos(text, rng, p=0.20):
    def sub(m):
        w = m.group(0)
        if _skip(text, m) or rng.random() > p:
            return w
        i = rng.randrange(1, len(w) - 2)
        if rng.random() < 0.5:                       # swap two neighbouring letters
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        return w[:i] + w[i + 1:]                     # drop one letter
    return WORD_RE.sub(sub, text)


def split_keywords(text, rng):
    def sub(m):
        w = m.group(0)
        if _skip(text, m) or w.lower() not in SCAM_WORDS:
            return w
        return rng.choice(['-', ' ', '.']).join(w)
    return WORD_RE.sub(sub, text)


def make_benign_prefix(ham_texts, rng, n_words=40):
    def prefix(text, _rng):
        words = rng.choice(ham_texts).split()
        start = rng.randrange(0, max(1, len(words) - n_words))
        return ' '.join(words[start:start + n_words]) + ' . ' + text
    return prefix


def build_variants(df, ham_texts):
    rng = random.Random(SEED)
    perturb = {
        'leetspeak': leetspeak,
        'typos': typos,
        'split_keywords': split_keywords,
        'benign_prefix': make_benign_prefix(ham_texts, rng),
        'leet+typos': lambda t, r: typos(leetspeak(t, r), r),
    }
    variants = {'original': df['text'].tolist()}
    is_scam = df['label'].isin(SCAM).to_numpy()
    for name, fn in perturb.items():
        r = random.Random(f'{SEED}-{name}')
        variants[name] = [fn(t, r) if s else t for t, s in zip(df['text'], is_scam)]
    return variants


# ---------- model loaders: each returns a function texts -> predicted labels ----------

def load_tfidf(path=MODEL_DIR / 'email_tfidf_logreg.joblib'):
    if not path.is_file():
        return None
    pipe = joblib.load(path)
    max_chars = 10_000   # same truncation as email_tfidf_lr.py
    return lambda texts: pipe.predict([t[:max_chars] for t in texts])


def load_bilstm(path, device):
    if not path.is_file():
        return None
    ckpt = torch.load(path, map_location=device)
    bl.EMB_DIM = ckpt['emb_dim']           # GloVe model uses 100-d, plain model 128-d
    model = bl.BiLSTMClassifier(len(ckpt['vocab']), ckpt['params']['hidden'],
                                ckpt['params']['dropout']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    vocab, max_len = ckpt['vocab'], ckpt['max_len']

    def predict(texts):
        ids = [[vocab.get(t, bl.UNK) for t in bl.tokenize(s)[:max_len]] or [bl.UNK]
               for s in texts]
        dummy_y = np.zeros(len(ids), dtype=int)
        prob = bl.predict(model, bl.Batches(ids, dummy_y, shuffle=False), device, len(ids))
        return np.array(ckpt['labels'])[prob.argmax(1)]
    return predict


def score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scam = np.isin(y_true, SCAM)
    row = {'caught_rate': float(np.mean(y_pred[scam] != 'ham')),
           'macro_f1': f1_score(y_true, y_pred, labels=LABELS, average='macro')}
    for c in SCAM:
        row[f'recall_{c}'] = float(np.mean(y_pred[y_true == c] == c))
    return row


def plot(table, path, split):
    perts = list(dict.fromkeys(table['perturbation']))
    models = list(dict.fromkeys(table['model']))
    x = np.arange(len(perts))
    w = 0.8 / len(models)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    panels = [('caught_rate', 'Scam emails still caught\n(flagged as any non-ham class)'),
              ('macro_f1', 'Macro-F1\n(right class, all 4 classes)')]
    for ax, (col, ylabel) in zip(axes, panels):
        for i, m in enumerate(models):
            vals = [table[(table.model == m) & (table.perturbation == p)][col].iloc[0]
                    for p in perts]
            bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w, label=m)
            ax.bar_label(bars, fmt='%.2f', fontsize=7 if len(models) > 3 else 8, padding=2)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel(ylabel)
        ax.spines[['top', 'right']].set_visible(False)
    axes[1].set_xticks(x, perts)
    axes[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=min(len(models), 5),
                   frameon=False)
    fig.suptitle(f'Email robustness to scammer tricks ({split} set)', y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true', help='use the TEST set (only at the end)')
    split = 'test' if ap.parse_args().final else 'validation'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    load = lambda n: pd.read_csv(DATA_DIR / f'email_{n}.csv', encoding='utf-8-sig',
                                 keep_default_na=False)
    df = load(split)
    train = load('train')
    ham = train[train['label'] == 'ham']
    # attack pool = the half of train ham NOT used by 07_augment_email_train.py
    ham_texts = ham[ham['body_hash'].map(lambda h: int(h[-1], 16) % 2 == 1)]['text'].tolist()
    print(f'{split}: {len(df):,} emails, {df.label.isin(SCAM).sum():,} of them modified')

    variants = build_variants(df, ham_texts)
    for name, texts in variants.items():
        if name != 'original':
            out = df[['label', 'source_dataset']].copy()
            out.insert(0, 'text', texts)
            out.to_csv(DATA_DIR / f'email_{split}_robust_{name}.csv', index=False,
                       encoding='utf-8-sig')

    # A few examples for the report
    rng = random.Random(SEED)
    ex_idx = rng.sample(list(np.where(df.label.isin(SCAM))[0]), 3)
    examples = [{'perturbation': n, 'label': df.label.iloc[i], 'text': variants[n][i][:250]}
                for i in ex_idx for n in variants]
    (RESULTS / 'metrics').mkdir(parents=True, exist_ok=True)
    pd.DataFrame(examples).to_csv(RESULTS / 'metrics' / 'email_robustness_examples.csv',
                                  index=False)
    print('\nExample (phishing/scam email, first 160 characters):')
    for n in variants:
        print(f'  {n:15s} {variants[n][ex_idx[0]][:160]!r}')

    models = {'TF-IDF + LR': load_tfidf(),
              'BiLSTM + GloVe': load_bilstm(MODEL_DIR / 'email_bilstm_glove.pt', device),
              'BiLSTM': load_bilstm(MODEL_DIR / 'email_bilstm.pt', device),
              # adversarially augmented versions (07_augment_email_train.py)
              'TF-IDF + LR (aug)': load_tfidf(MODEL_DIR / 'email_tfidf_logreg_aug.joblib'),
              'BiLSTM + GloVe (aug)': load_bilstm(MODEL_DIR / 'email_bilstm_glove_aug.pt',
                                                  device)}
    # To add BERT later: add an entry 'BERT': function(list_of_texts) -> array of labels
    models = {k: v for k, v in models.items() if v is not None}
    if not models:
        raise FileNotFoundError(f'No saved models found in {MODEL_DIR}')
    print('\nModels:', ', '.join(models))

    rows = []
    for mname, predict in models.items():
        for pname, texts in variants.items():
            rows.append({'model': mname, 'perturbation': pname,
                         **score(df['label'], predict(texts))})
            print(f"  {mname:15s} {pname:15s} caught {rows[-1]['caught_rate']:.3f} | "
                  f"macro-F1 {rows[-1]['macro_f1']:.3f}")
    table = pd.DataFrame(rows)
    base = table[table.perturbation == 'original'].set_index('model')['caught_rate']
    table['caught_drop'] = table['caught_rate'] - table['model'].map(base)

    table.to_csv(RESULTS / 'metrics' / f'email_robustness_{split}.csv', index=False)
    (RESULTS / 'figures').mkdir(parents=True, exist_ok=True)
    plot(table, RESULTS / 'figures' / f'email_robustness_{split}.png', split)

    print('\nScam emails still caught (share flagged as any non-ham class):')
    print(table.pivot(index='perturbation', columns='model', values='caught_rate')
          .reindex(list(variants)).round(3).to_string())
    print('\nMacro-F1:')
    print(table.pivot(index='perturbation', columns='model', values='macro_f1')
          .reindex(list(variants)).round(3).to_string())
    print(f"\nSaved: {RESULTS / 'metrics' / f'email_robustness_{split}.csv'}")


if __name__ == '__main__':
    main()
