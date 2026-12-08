"""FinBuddy: clean email text and create the 80/10/10 train/val/test split.

Input:   Code/data/processed/email_multiclass.csv   (from 03_prepare_email.py)
Outputs: Code/data/processed/email_train.csv
         Code/data/processed/email_validation.csv
         Code/data/processed/email_test.csv
(same naming and folder as the SMS split: sms_train / sms_validation / sms_test)

Each output has: text, label, source_dataset, label_status, body_hash.

Why this cleaning step exists
-----------------------------
Phishing comes only from Nazario and financial_scam only from Nigerian_Fraud,
so a model can learn "which collection is this from" instead of "is this a
scam". To reduce that shortcut we:
  * use ONLY subject + body (sender, receiver, date, urls columns are dropped)
  * decode MIME-encoded subjects (=?utf-8?Q?...?=), which mostly occur in Nazario
  * collapse \r, tabs and repeated whitespace (formatting differs by source)
  * replace URLs, email addresses and long digit runs with placeholder tokens
  * replace years (1980-2039) with <YEAR>: each source was collected in a
    different era, so years alone (2001 = Enron ham, 2016+ = Nazario phishing)
    would let the model guess the class without reading the message
  * remove long random-looking strings (tracking IDs / base64 junk)
The original text stays in email_multiclass.csv; only the model input changes.

Run from anywhere:  python Code/src/preprocessing/05_clean_split_email.py
"""
from email.header import decode_header, make_header
from pathlib import Path
import hashlib
import re
import pandas as pd
from sklearn.model_selection import train_test_split

CODE_DIR = Path(__file__).resolve().parents[2]
INPUT = CODE_DIR / 'data' / 'processed' / 'email_multiclass.csv'
SPLIT_DIR = CODE_DIR / 'data' / 'processed'
SEED = 42
LABELS = ['ham', 'spam', 'phishing', 'financial_scam']

URL_RE = re.compile(r'(https?://\S+|www\.\S+)', re.I)
EMAIL_RE = re.compile(r'\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b')
NUM_RE = re.compile(r'\+?\d[\d\-\s().]{6,}\d')          # phone / account numbers
YEAR_RE = re.compile(r'\b(19[89]\d|20[0-3]\d)\b')       # years reveal the source era
JUNK_RE = re.compile(r'\b[A-Za-z0-9+/=_-]{30,}\b')        # tracking ids, base64
SPACE_RE = re.compile(r'\s+')


def decode_subject(subject):
    """Turn '=?utf-8?Q?Check=20Your?=' into 'Check Your'."""
    if '=?' not in subject:
        return subject
    try:
        return str(make_header(decode_header(subject)))
    except Exception:
        return subject


def clean_text(subject, body):
    text = f'{decode_subject(subject)} . {body}'
    text = URL_RE.sub(' <URL> ', text)
    text = EMAIL_RE.sub(' <EMAIL> ', text)
    text = NUM_RE.sub(' <NUM> ', text)
    text = YEAR_RE.sub(' <YEAR> ', text)
    text = JUNK_RE.sub(' ', text)
    return SPACE_RE.sub(' ', text).strip()


def fingerprint(text):
    return hashlib.sha256(SPACE_RE.sub(' ', text.casefold()).encode('utf-8')).hexdigest()


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(f'Run 03_prepare_email.py first: {INPUT}')
    df = pd.read_csv(INPUT, dtype='string', encoding='utf-8-sig', keep_default_na=False)
    print(f'Input emails: {len(df):,}')

    df['text'] = [clean_text(s, b) for s, b in zip(df['subject'], df['body'])]
    df = df[df['text'].str.len() > 0]

    # Cleaning can make two emails identical (e.g. same template, different URL).
    # Drop those so the same text can never be in both train and test.
    df['body_hash'] = df['text'].map(fingerprint)
    conflicts = df.groupby('body_hash')['label'].nunique()
    bad = set(conflicts[conflicts > 1].index)
    before = len(df)
    df = df[~df['body_hash'].isin(bad)].drop_duplicates('body_hash')
    print(f'Removed after cleaning: {before - len(df):,} duplicates / conflicts '
          f'({len(bad):,} conflicting groups)')

    df = df[['text', 'label', 'source_dataset', 'label_status', 'body_hash']]

    train, hold = train_test_split(df, test_size=0.20, stratify=df['label'],
                                   random_state=SEED)
    val, test = train_test_split(hold, test_size=0.50, stratify=hold['label'],
                                 random_state=SEED)
    splits = {'train': train, 'validation': val, 'test': test}

    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        overlap = set(splits[a]['body_hash']) & set(splits[b]['body_hash'])
        assert not overlap, f'Leakage: {len(overlap)} texts shared by {a}/{b}'

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, part in splits.items():
        part = part.reset_index(drop=True)
        part.to_csv(SPLIT_DIR / f'email_{name}.csv', index=False, encoding='utf-8-sig')
        counts = part['label'].value_counts().reindex(LABELS, fill_value=0)
        summary.append(counts.rename(name))
        print(f'{name:10s}: {len(part):,} rows -> {SPLIT_DIR / f"email_{name}.csv"}')
    table = pd.concat(summary, axis=1)
    table['total'] = table.sum(axis=1)
    print('\nClass counts per split:\n' + table.to_string())
    print('\nNo text appears in more than one split. Fit TF-IDF / tokenizers on train only.')


if __name__ == '__main__':
    main()
