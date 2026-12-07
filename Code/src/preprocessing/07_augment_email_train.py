"""FinBuddy: adversarial data augmentation for the email TRAIN set.

Problem found by email_robustness.py: putting ~40 words of normal (ham) email
text in front of a scam lets 27-40% of scams slip through as ham.
Defence: show the models scams that contain normal text during training.

What this script does
  * Splits the ham emails of the TRAIN set into two fixed, non-overlapping pools
    (by the email's hash, so every script gets the same split):
        augmentation pool -> used here to build training examples
        attack pool       -> used only by email_robustness.py for the attack
    So the model never trains on the exact text used to attack it.
  * Copies 30% of the spam / phishing / financial_scam training emails and adds
    20-60 words of normal email text: at the START for 70% of copies, at the
    END for 30% (variety, so the model does not just learn one position).
    The copies keep their original scam label.
  * Validation and test sets are NOT changed.

Input : Code/data/processed/email_train.csv
Output: Code/data/processed/email_train_aug.csv  (original rows + augmented copies,
        column `augmented` = True for the new copies)

Run:  python Code/src/preprocessing/07_augment_email_train.py
Then: python Code/src/models/email_tfidf_lr.py --augmented
      python Code/src/models/email_bilstm_glove.py --glove <glove file> --augmented
"""
from pathlib import Path
import random

import pandas as pd

CODE_DIR = next(p for p in Path(__file__).resolve().parents if p.name == 'Code')  # works at any folder depth
DATA_DIR = CODE_DIR / 'data' / 'processed'
SEED = 42
SCAM = ['spam', 'phishing', 'financial_scam']
AUG_FRACTION = 0.30
MIN_WORDS, MAX_WORDS = 20, 60
START_SHARE = 0.70


def ham_pools(train):
    """Same fixed split of train ham used by email_robustness.py."""
    ham = train[train['label'] == 'ham']
    in_attack = ham['body_hash'].map(lambda h: int(h[-1], 16) % 2 == 1)
    return ham[~in_attack]['text'].tolist(), ham[in_attack]['text'].tolist()


def snippet(texts, rng):
    words = rng.choice(texts).split()
    n = rng.randint(MIN_WORDS, MAX_WORDS)
    start = rng.randrange(0, max(1, len(words) - n))
    return ' '.join(words[start:start + n])


def main():
    train = pd.read_csv(DATA_DIR / 'email_train.csv', encoding='utf-8-sig',
                        keep_default_na=False)
    aug_pool, attack_pool = ham_pools(train)
    print(f'Train: {len(train):,} emails | ham pools: {len(aug_pool):,} for augmentation, '
          f'{len(attack_pool):,} reserved for the robustness attack')

    rng = random.Random(SEED)
    scam = train[train['label'].isin(SCAM)]
    chosen = scam.groupby('label').sample(frac=AUG_FRACTION, random_state=SEED).copy()

    texts = []
    for text in chosen['text']:
        extra = snippet(aug_pool, rng)
        texts.append(f'{extra} . {text}' if rng.random() < START_SHARE else f'{text} . {extra}')
    chosen['text'] = texts
    chosen['body_hash'] = chosen['body_hash'] + '_aug'
    chosen['augmented'] = True

    train['augmented'] = False
    out = pd.concat([train, chosen], ignore_index=True).sample(frac=1, random_state=SEED)
    out.to_csv(DATA_DIR / 'email_train_aug.csv', index=False, encoding='utf-8-sig')

    print(f'Added {len(chosen):,} augmented scam emails -> {len(out):,} training emails')
    print(chosen['label'].value_counts().rename('augmented copies').to_string())
    print(f'Saved: {DATA_DIR / "email_train_aug.csv"}')


if __name__ == '__main__':
    main()
