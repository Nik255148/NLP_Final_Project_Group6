"""FinBuddy email transformer with noise augmentation (before/after robustness comparison).

Retrains the model of 03_email_bert.py on: original train emails + one noisy copy of a
random AUG_FRAC of the emails in EVERY class (same share per class, so noise itself is not
a class cue). The original model in models/email_bert/ is not touched.

Training noise : typos (5-20% of words), leetspeak (15%), or both. Drawn with different
                 random seeds from the ones used in evaluation.
Seen types     : typo_10, typo_20, leetspeak  (same noise family as training)
Partly seen    : combined                     (typos + leetspeak + unseen synonyms)
Unseen types   : synonyms, char_split, url_raw
Improvement on "seen" types shows the model learned that noise; only the unseen types say
something about robustness in general.

TF-IDF + LR is refit with the same augmented data, so the comparison is like for like.

Output: Code/models/email_bert_aug/
        Code/results/metrics/email_bert_aug_*           (shared evaluate() outputs)
        Code/results/metrics/email_robustness_aug_{val|TEST}.csv
        Code/results/figures/email_robustness_aug_{val|TEST}.png

Run:  python Code/src/models/05_email_bert_augmented.py                  # train + validation
      python Code/src/models/05_email_bert_augmented.py --frac 0.02 --epochs 1   # smoke test
      python Code/src/models/05_email_bert_augmented.py --eval-only      # no retraining
      python Code/src/models/05_email_bert_augmented.py --final          # test set, no retraining
"""
from pathlib import Path
import argparse
import importlib.util
import json
import random
import shutil

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent


def _load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rob = _load_script('email_robustness', '04_email_robustness.py')
bert = rob.email_bert                      # 03_email_bert.py, already loaded by 04
plt = rob.plt

LABELS, SEED = rob.LABELS, rob.SEED
MODEL_DIR = rob.MODEL_DIR
AUG_FRAC = 0.5
SEEN = {'typo_10': 'seen', 'typo_20': 'seen', 'leetspeak': 'seen', 'combined': 'partly seen',
        'synonyms': 'unseen', 'char_split': 'unseen', 'url_raw': 'unseen', 'clean': '-'}


def augment(train):
    """Original train rows + noisy copies of AUG_FRAC of each class."""
    picked = train.groupby('label', group_keys=False).sample(frac=AUG_FRAC, random_state=SEED)
    rng = random.Random(f'{SEED}-train-augmentation')
    typo = lambda t: rob.word_edit(rob._typo, rng.uniform(0.05, 0.20))(t, rng)
    leet = lambda t: rob.word_edit(rob._leet, 0.15)(t, rng)
    noisy = []
    for t in picked['text']:
        kind = rng.choice(['typo', 'leet', 'both'])
        noisy.append(typo(t) if kind == 'typo' else leet(t) if kind == 'leet' else leet(typo(t)))
    return pd.concat([train, picked.assign(text=noisy)], ignore_index=True)


def plot(df, path, split_name):
    """Dot plot of macro-F1; marker shape + colour identify the model (no colour-only cue)."""
    style = {'DistilBERT': ('#2a78d6', 'o'), 'TF-IDF + LR': ('#eb6834', 's'),
             'DistilBERT + aug': ('#1baf7a', 'D')}
    pert = list(rob.PERTURBATIONS)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.4), facecolor='#fcfcfb')
    ax.set_facecolor('#fcfcfb')
    for m, (c, mk) in style.items():
        s = df[df.model == m].set_index('perturbation')['macro_f1']
        ax.scatter([s[p] for p in pert], range(len(pert)), s=70, color=c, marker=mk,
                   edgecolor='#fcfcfb', linewidth=1.5, zorder=3, label=m)
    ax.set_yticks(range(len(pert)), [p if SEEN[p] == '-' else f'{p} ({SEEN[p]})' for p in pert],
                  color='#0b0b0b')
    ax.set_xlabel('Macro-F1 (axis does not start at 0)', color='#52514e')
    ax.grid(axis='x', color='#e8e7e3', lw=0.8)
    ax.set_axisbelow(True)
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#c3c2b7')
    ax.tick_params(colors='#52514e', length=0)
    ax.set_title(f'Effect of noise augmentation ({split_name} set)', color='#0b0b0b',
                 fontsize=11, loc='left', pad=28)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true',
                    help='evaluate the saved model on the TEST set (implies --eval-only)')
    ap.add_argument('--eval-only', action='store_true', help='use the saved model, no training')
    ap.add_argument('--frac', type=float, default=1.0)
    ap.add_argument('--model', default='distilbert-base-uncased')
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--max-len', type=int, default=256)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--grad-ckpt', action='store_true')
    args = ap.parse_args()
    smoke = args.frac < 1.0
    if smoke and args.final:
        ap.error('--final needs the full data')

    train, val = rob.load('train'), rob.load('validation')
    if smoke:
        sample = lambda d: d.groupby('label', group_keys=False).sample(
            frac=args.frac, random_state=SEED)
        train, val = sample(train), sample(val)
    aug = augment(train)
    print(f'train {len(train):,} -> {len(aug):,} with noisy copies | validation {len(val):,}')
    print((aug['label'].value_counts() / train['label'].value_counts()).round(3).to_string())

    # smoke-test files stay out of the shared project folder
    results = Path.home() / '.finbuddy_smoke' if smoke else rob.RESULTS
    out_dir = results / 'email_bert_aug' if smoke else MODEL_DIR / 'email_bert_aug'
    for sub in ('metrics', 'figures'):
        (results / sub).mkdir(parents=True, exist_ok=True)

    # 1. Train (best epoch by macro-F1 on the CLEAN validation set, as in 03)
    if not (args.eval_only or args.final):
        run = 'email_bert_aug' + ('_smoke' if smoke else '')
        trainer, tok, log = bert.train_model(aug, val, LABELS, args, run)
        trainer.save_model(str(out_dir))
        tok.save_pretrained(str(out_dir))
        with open(out_dir / 'finbuddy_config.json', 'w') as f:
            json.dump({'labels': LABELS, 'max_len': args.max_len, 'head_frac': bert.HEAD_FRAC,
                       'char_cap': bert.CHAR_CAP, 'base_model': args.model,
                       'epochs': args.epochs, 'lr': args.lr, 'train_rows': len(aug),
                       'aug_frac': AUG_FRAC}, f, indent=2)
        log.to_csv(results / 'metrics' / 'email_bert_aug_epoch_log.csv', index=False)
        print(f'Saved model: {out_dir}')
        del trainer
        torch.cuda.empty_cache()
        shutil.rmtree(bert.CKPT_DIR / run, ignore_errors=True)

    # 2. Standard evaluation + predictions
    ev = rob.load('test') if args.final else val
    split_name, tag = ('test', 'TEST') if args.final else ('validation', 'val')
    y = ev['label'].to_numpy()
    models = {'DistilBERT': rob.load_bert(MODEL_DIR / 'email_bert'),
              'DistilBERT + aug': rob.load_bert(out_dir),
              'TF-IDF + LR': rob.fit_tfidf(train),
              'TF-IDF + LR + aug': rob.fit_tfidf(aug)}
    name = f'email_bert_aug_{tag}'
    prob = models['DistilBERT + aug'](ev['text'].tolist())
    pred = np.array(LABELS)[prob.argmax(1)]
    bert.evaluate(y, pred, prob, LABELS, name, results,
                  title=f'Email DistilBERT + noise augmentation ({split_name} set)')
    preds = pd.DataFrame({'text': ev['text'].str[:300].to_numpy(), 'true': y, 'pred': pred,
                          'source_dataset': ev['source_dataset'].to_numpy()})
    for i, l in enumerate(LABELS):
        preds[f'p_{l}'] = prob[:, i].round(5)
    preds.to_csv(results / 'metrics' / f'{name}_predictions.csv', index=False)
    by_src = (pd.DataFrame({'src': ev['source_dataset'].to_numpy(), 'ok': pred == y})
              .groupby('src')['ok'].agg(['mean', 'size'])
              .rename(columns={'mean': 'accuracy', 'size': 'n'}))
    by_src.to_csv(results / 'metrics' / f'{name}_accuracy_by_source.csv')
    print(by_src.round(4).to_string())

    # 3. Robustness, before vs after
    rows, clean_pred = [], {}
    fs = y == 'financial_scam'
    for p in rob.PERTURBATIONS:
        texts = rob.perturb(ev['text'].tolist(), p)
        for m, predict in models.items():
            pr = np.array(LABELS)[predict(texts).argmax(1)]
            clean_pred.setdefault(m, pr)
            rows.append({'model': m, 'perturbation': p, 'in_training': SEEN[p],
                         **rob.score(y, pr, clean_pred[m]),
                         # where do missed financial scams go?
                         'fin_scam_as_spam': float((pr[fs] == 'spam').mean()),
                         'fin_scam_as_phishing': float((pr[fs] == 'phishing').mean()),
                         'fin_scam_as_ham': float((pr[fs] == 'ham').mean())})
    df = pd.DataFrame(rows)
    df.to_csv(results / 'metrics' / f'email_robustness_aug_{tag}.csv', index=False)
    plot(df, results / 'figures' / f'email_robustness_aug_{tag}.png', split_name)
    for col in ['macro_f1', 'recall_ham', 'recall_phishing', 'recall_financial_scam',
                'fin_scam_as_spam', 'fin_scam_as_ham']:
        print(f'\n{col}')
        print(df.pivot(index='perturbation', columns='model', values=col)
              .loc[list(rob.PERTURBATIONS), list(models)].round(4).to_string())


if __name__ == '__main__':
    main()
