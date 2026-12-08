"""FinBuddy email robustness test: how much do the models degrade when messages are
modified the way scammers modify them to slip past filters?

Compares the fine-tuned transformer (models/email_bert/, from 03_email_bert.py) with the
TF-IDF + LR baseline (refit here with its best validation setting from
02_email_tfidf_lr.py: ngram_range=(1, 2), C=8.0 -- its saved .joblib isn't in models/).

Perturbations (applied to every email in the evaluated split; seeded, deterministic):
  clean        original text
  typo_10      ~10% of words (len>=4) get one char edit (swap/delete/insert/replace)
  typo_20      same, ~20% of words
  leetspeak    ~15% of words: o->0, i->1, e->3, a->@, s->$  (e.g. "PayPa1", "acc0unt")
  synonyms     context-free swaps of common scam/finance words (account->profile, ...)
  char_split   ~10% of words split with spaces/dots ("v e r i f y", "b.a.n.k")
  url_raw      <URL>/<EMAIL> placeholders replaced with realistic raw URLs / addresses
               (tests reliance on the preprocessing placeholders)
  combined     typo_10 + leetspeak + synonyms
Note: the synonym map is a hand-made, context-free list, so some swaps are clumsy;
the goal is meaning-preserving word changes, not fluent paraphrase.

Metrics per (model, perturbation): macro-F1, accuracy, non-ham recall (share of
spam/phishing/financial_scam still flagged as not-ham), per-class recall, and flip rate
(share of predictions that changed vs. the clean text).

Output: Code/results/metrics/email_robustness_{val|TEST}.csv
        Code/results/metrics/email_robustness_examples.csv   (perturbed samples)
        Code/results/figures/email_robustness_{val|TEST}.png

Run:  python Code/src/models/04_email_robustness.py [--final]
"""
from pathlib import Path
import argparse
import importlib.util
import json
import random
import re
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

CODE_DIR = next(p for p in Path(__file__).resolve().parents if p.name == 'Code')  # works at any folder depth
SPLIT_DIR = CODE_DIR / 'data' / 'processed'
MODEL_DIR = CODE_DIR / 'models'
RESULTS = CODE_DIR / 'results'
LABELS = ['ham', 'spam', 'phishing', 'financial_scam']
SEED = 42

# reuse the exact tokenization (head+tail truncation) used in training
_spec = importlib.util.spec_from_file_location(
    'email_bert', Path(__file__).resolve().parent / '03_email_bert.py')
email_bert = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(email_bert)


def load(name):
    return pd.read_csv(SPLIT_DIR / f'email_{name}.csv', encoding='utf-8-sig',
                       keep_default_na=False)


# ---------------------------------------------------------------- perturbations
# placeholders (<URL>, <EMAIL>, ...) are matched first so they are never edited
WORD = re.compile(r'<[A-Z]+>|[A-Za-z]{4,}')
ANY_WORD = re.compile(r'<[A-Z]+>|[A-Za-z]+')
PLACEHOLDER = re.compile(r'<[A-Z]+>')
LEET = {'o': '0', 'i': '1', 'e': '3', 'a': '@', 's': '$', 'l': '1'}
SYNONYMS = {
    'account': ['profile', 'acct'], 'accounts': ['profiles'],
    'verify': ['confirm', 'validate'], 'verification': ['confirmation', 'validation'],
    'urgent': ['time-sensitive', 'pressing'], 'urgently': ['immediately', 'promptly'],
    'immediately': ['right away', 'at once'], 'money': ['funds', 'cash'],
    'bank': ['financial institution', 'lender'], 'password': ['passcode', 'login code'],
    'click': ['tap', 'select'], 'link': ['hyperlink', 'url'], 'free': ['complimentary', 'no-cost'],
    'offer': ['deal', 'promotion'], 'transfer': ['wire', 'remittance'],
    'million': ['mn', 'millions'], 'business': ['venture', 'deal'],
    'confidential': ['private', 'secret'], 'security': ['safety', 'protection'],
    'suspended': ['locked', 'frozen'], 'update': ['refresh', 'renew'],
    'information': ['info', 'details'], 'details': ['particulars', 'info'],
    'credit': ['loan', 'card'], 'payment': ['remittance', 'settlement'],
    'winner': ['lucky recipient', 'selected person'], 'prize': ['reward', 'award'],
    'claim': ['collect', 'redeem'], 'contact': ['reach', 'get in touch with'],
    'reply': ['respond', 'write back'], 'assistance': ['help', 'support'],
    'please': ['kindly', 'pls'], 'dear': ['hello', 'greetings'],
    'company': ['firm', 'corporation'], 'customer': ['client', 'user'],
    'order': ['purchase', 'request'], 'price': ['cost', 'rate'],
    'cheap': ['low-cost', 'affordable'], 'buy': ['purchase', 'get'],
    'save': ['keep', 'reduce costs'], 'email': ['message', 'mail'],
    'login': ['sign-in', 'log-on'], 'confirm': ['verify', 'validate'],
    'fund': ['money', 'capital'], 'funds': ['money', 'capital'],
    'investment': ['venture', 'opportunity'], 'government': ['authorities', 'state'],
    'deposit': ['lodgment', 'placement'], 'beneficiary': ['recipient', 'heir'],
    'percent': ['pct', 'per cent'], 'today': ['now', 'this day'],
}
FAKE_URLS = ['http://secure-account-verify.com/login?id=88231', 'https://bit.ly/3xQ9kLm',
             'http://www.paypa1-support.net/update', 'https://docs-share.online/file/7731',
             'http://192.168.14.22/bank/confirm.php', 'https://www.example-shop.com/deals']
FAKE_EMAILS = ['support.team@secure-mail.net', 'john.smith@gmail.com',
               'claims-dept@intl-trust.org', 'service@account-help.co']


def _typo(w, rng):
    i = rng.randrange(len(w) - 1)
    op = rng.choice('sdir')
    if op == 's':
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if op == 'd':
        return w[:i] + w[i + 1:]
    c = rng.choice('abcdefghijklmnopqrstuvwxyz')
    return w[:i] + c + w[i:] if op == 'i' else w[:i] + c + w[i + 1:]


def _leet(w, rng):
    out = [LEET.get(ch.lower(), ch) if rng.random() < 0.6 else ch for ch in w]
    s = ''.join(out)
    return s if s != w else w[:-1] + LEET.get(w[-1].lower(), w[-1])


def _split(w, rng):
    return rng.choice([' ', '.']).join(w)


def _match_case(src, rep):
    return rep.upper() if src.isupper() else rep.capitalize() if src[0].isupper() else rep


def word_edit(fn, rate):
    def apply(text, rng):
        def rep(m):
            w = m.group(0)
            return w if w.startswith('<') or rng.random() >= rate else fn(w, rng)
        return WORD.sub(rep, text)
    return apply


def synonyms(text, rng):
    def rep(m):
        w = m.group(0)
        opts = None if w.startswith('<') else SYNONYMS.get(w.lower())
        return _match_case(w, rng.choice(opts)) if opts else w
    return ANY_WORD.sub(rep, text)


def url_raw(text, rng):
    return PLACEHOLDER.sub(lambda m: rng.choice(FAKE_URLS) if m.group(0) == '<URL>'
                           else rng.choice(FAKE_EMAILS) if m.group(0) == '<EMAIL>'
                           else m.group(0), text)


PERTURBATIONS = {
    'clean': lambda t, rng: t,
    'typo_10': word_edit(_typo, 0.10),
    'typo_20': word_edit(_typo, 0.20),
    'leetspeak': word_edit(_leet, 0.15),
    'synonyms': synonyms,
    'char_split': word_edit(_split, 0.10),
    'url_raw': url_raw,
    'combined': lambda t, rng: synonyms(word_edit(_leet, 0.15)(word_edit(_typo, 0.10)(t, rng), rng), rng),
}


def perturb(texts, name):
    rng = random.Random(f'{SEED}-{name}')
    return [PERTURBATIONS[name](t, rng) for t in texts]


# ---------------------------------------------------------------- models
def fit_tfidf(train):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True,
                          max_features=100_000, strip_accents='unicode', lowercase=True)
    clf = OneVsRestClassifier(LogisticRegression(
        C=8.0, max_iter=2000, class_weight='balanced', solver='liblinear', random_state=SEED))
    clf.fit(vec.fit_transform(train['text']), train['label'])
    order = [list(clf.classes_).index(l) for l in LABELS]
    return lambda texts: clf.predict_proba(vec.transform(texts))[:, order]


def load_bert(path):
    cfg = json.load(open(path / 'finbuddy_config.json'))
    tok = AutoTokenizer.from_pretrained(path)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    collate = DataCollatorWithPadding(tok)

    @torch.no_grad()
    def predict(texts, batch=64):
        ids = email_bert.head_tail_encode(list(texts), tok, cfg['max_len'])
        order = np.argsort([len(x) for x in ids])          # length-sorted -> less padding
        probs = np.zeros((len(ids), len(LABELS)), dtype=np.float32)
        for s in range(0, len(ids), batch):
            idx = order[s:s + batch]
            enc = collate([{'input_ids': ids[i], 'attention_mask': [1] * len(ids[i])} for i in idx])
            with torch.autocast(device, enabled=device == 'cuda'):
                logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
            probs[idx] = torch.softmax(logits.float(), -1).cpu().numpy()
        return probs
    return predict


# ---------------------------------------------------------------- metrics + plot
def score(y, pred, clean_pred):
    nonham = y != 'ham'
    row = {'macro_f1': f1_score(y, pred, labels=LABELS, average='macro'),
           'accuracy': accuracy_score(y, pred),
           'nonham_recall': float((pred[nonham] != 'ham').mean()),
           'flip_rate': float((pred != clean_pred).mean())}
    for l in LABELS:
        row[f'recall_{l}'] = float((pred[y == l] == l).mean())
    return row


def plot(df, path, split_name):
    """Dot plot: macro-F1 per perturbation, one dot per model (blue/orange slots 1-2)."""
    colors = {'DistilBERT': '#2a78d6', 'TF-IDF + LR': '#eb6834'}
    pert = list(PERTURBATIONS)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor='#fcfcfb')
    ax.set_facecolor('#fcfcfb')
    for y, p in enumerate(pert):
        vals = df[df.perturbation == p].set_index('model')['macro_f1']
        ax.plot([vals.min(), vals.max()], [y, y], color='#d6d5d0', lw=2, zorder=1)
        for m, c in colors.items():
            ax.scatter(vals[m], y, s=70, color=c, edgecolor='#fcfcfb', linewidth=2, zorder=3,
                       label=m if y == 0 else None)
            ha, dx = ('left', 0.006) if vals[m] >= vals.drop(m).iloc[0] else ('right', -0.006)
            ax.text(vals[m] + dx, y, f'{vals[m]:.3f}', va='center', ha=ha, fontsize=8,
                    color='#52514e')
    ax.set_yticks(range(len(pert)), pert, color='#0b0b0b')
    ax.set_xlabel('Macro-F1', color='#52514e')
    lo = df.macro_f1.min()
    ax.set_xlim(max(0, lo - 0.06), 1.0)
    ax.grid(axis='x', color='#e8e7e3', lw=0.8)
    ax.set_axisbelow(True)
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#c3c2b7')
    ax.tick_params(colors='#52514e', length=0)
    ax.set_title(f'Email robustness: macro-F1 under perturbation ({split_name} set)',
                 color='#0b0b0b', fontsize=11, loc='left')
    ax.legend(loc='lower left', frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true',
                    help='evaluate on the held-out TEST set (only once, at the end)')
    final = ap.parse_args().final
    train = load('train')
    ev = load('test' if final else 'validation')
    split_name = 'test' if final else 'validation'
    y = ev['label'].to_numpy()
    print(f'train {len(train):,} | {split_name} {len(ev):,}')

    t = time.time()
    models = {'DistilBERT': load_bert(MODEL_DIR / 'email_bert'), 'TF-IDF + LR': fit_tfidf(train)}
    print(f'models ready in {time.time() - t:.0f}s')

    rows, examples, clean_pred = [], [], {}
    # examples: a few non-ham emails, shown under every perturbation (for the report)
    ex_idx = ev.reset_index(drop=True).query('label != "ham"').sample(4, random_state=SEED).index
    for p in PERTURBATIONS:
        texts = perturb(ev['text'].tolist(), p)
        for i in ex_idx:
            examples.append({'perturbation': p, 'row': int(i), 'label': y[i], 'text': texts[i][:400]})
        for m, predict in models.items():
            t = time.time()
            pred = np.array(LABELS)[predict(texts).argmax(1)]
            clean_pred.setdefault(m, pred)
            rows.append({'model': m, 'perturbation': p, **score(y, pred, clean_pred[m])})
            print(f'  {p:11s} {m:12s} macro-F1 {rows[-1]["macro_f1"]:.4f} | '
                  f'non-ham recall {rows[-1]["nonham_recall"]:.4f} | '
                  f'flips {rows[-1]["flip_rate"]:.4f} ({time.time() - t:.0f}s)')

    df = pd.DataFrame(rows)
    clean = df[df.perturbation == 'clean'].set_index('model')['macro_f1']
    df['f1_drop'] = df.apply(lambda r: clean[r.model] - r.macro_f1, axis=1)
    tag = 'TEST' if final else 'val'
    (RESULTS / 'metrics').mkdir(parents=True, exist_ok=True)
    (RESULTS / 'figures').mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / 'metrics' / f'email_robustness_{tag}.csv', index=False)
    pd.DataFrame(examples).to_csv(RESULTS / 'metrics' / 'email_robustness_examples.csv', index=False)
    plot(df, RESULTS / 'figures' / f'email_robustness_{tag}.png', split_name)

    print('\nMacro-F1 by perturbation:')
    print(df.pivot(index='perturbation', columns='model', values='macro_f1')
          .loc[list(PERTURBATIONS)].round(4).to_string())
    print('\nNon-ham recall (scams still caught):')
    print(df.pivot(index='perturbation', columns='model', values='nonham_recall')
          .loc[list(PERTURBATIONS)].round(4).to_string())


if __name__ == '__main__':
    main()
