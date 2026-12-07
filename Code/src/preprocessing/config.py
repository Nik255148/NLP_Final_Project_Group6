"""FinBuddy preprocessing: single source of truth for paths and label rules.

Place this directory at Code/src/preprocessing. Each of the three entry-point
scripts writes exactly one CSV to Code/data/processed; reports go to stdout.
"""
from pathlib import Path
import csv
import hashlib
import re
import sys
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = CODE_DIR / 'data' / 'raw'
OUTPUT_DIR = CODE_DIR / 'data' / 'processed'
SMS_INPUT = RAW_DIR / 'Dataset_5971.csv'
SMISHTANK_INPUT = RAW_DIR / 'smishtank_original.csv'
EMAIL_SOURCES = {
    'SpamAssassin': RAW_DIR / 'SpamAssasin.csv',
    'TREC_05': RAW_DIR / 'TREC_05.csv',
    'Nazario': RAW_DIR / 'Nazario.csv',
    'Nigerian_Fraud': RAW_DIR / 'Nigerian_Fraud.csv',
}
SMS_OUTPUT = OUTPUT_DIR / 'sms_final.csv'
SMISHTANK_OUTPUT = OUTPUT_DIR / 'smishtank_cleaned.csv'
EMAIL_OUTPUT = OUTPUT_DIR / 'email_multiclass.csv'
SMS_LABELS = {'ham', 'spam', 'smishing'}
EMAIL_LABELS = {'ham', 'spam', 'phishing', 'financial_scam'}

# IMPORTANT: Numeric label mappings must be verified against source documentation.
# Source-derived categories are provisional, not independently verified labels.
NUMERIC_EMAIL_LABELS = {
    'SpamAssassin': {'0': 'ham', '1': 'spam'},
    'TREC_05': {'0': 'ham', '1': 'spam'},
}
SOURCE_INFERRED_LABELS = {
    'Nazario': 'phishing',
    'Nigerian_Fraud': 'financial_scam',
}
TEXT_EMAIL_LABELS = {
    'ham': 'ham', 'legitimate': 'ham', 'legit': 'ham', 'benign': 'ham',
    'spam': 'spam', 'junk': 'spam', 'phishing': 'phishing', 'phish': 'phishing',
    'financial scam': 'financial_scam', 'financial_scam': 'financial_scam',
}
URL_RE = re.compile(r'https?://[^\s<>"\']+|www\.[^\s<>"\']+', re.I)


def normalize(value):
    """Normalize only for matching; preserve original message text in output."""
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return ''
    return re.sub(r'\s+', ' ', str(value).strip().casefold())


def text_hash(value):
    return hashlib.sha256(normalize(value).encode('utf-8')).hexdigest()


def read_source(path):
    """Read a source without silently skipping malformed CSV rows."""
    if not path.is_file():
        raise FileNotFoundError(f'Missing source: {path}')
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10
    errors = []
    for encoding in ('utf-8-sig', 'cp1252', 'latin1'):
        try:
            # Python engine handles unusually large quoted fields in TREC.
            return pd.read_csv(path, encoding=encoding, engine='python',
                               on_bad_lines='error', dtype='string', keep_default_na=True)
        except (UnicodeError, pd.errors.ParserError, csv.Error) as exc:
            errors.append(f'{encoding}: {exc}')
    raise ValueError(f'Unable to read {path}: ' + ' | '.join(errors))


def find_column(df, *names):
    actual = {normalize(c): c for c in df.columns}
    return next((actual[normalize(n)] for n in names if normalize(n) in actual), None)


def get_text_column(df, *names):
    col = find_column(df, *names)
    if col is None:
        return pd.Series('', index=df.index, dtype='string')
    return df[col].astype('string').fillna('').str.strip()


def save_one(df, path):
    """Save one CSV, replacing its prior version only after successful processing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    try:
        df.to_csv(tmp, index=False, encoding='utf-8-sig')
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f'Saved: {path} ({len(df):,} rows)')


def email_label(value, source):
    """Return (target label, provenance). Source inference is NOT verified truth.

    Some Nazario/Nigerian_Fraud exports contain numeric source labels that
    are not part of the binary ham/spam mapping. We retain these as explicitly
    SOURCE-INFERRED labels, never as independently verified examples.
    Unknown textual labels remain unresolved instead of being overwritten.
    """
    key = normalize(value)
    if key in TEXT_EMAIL_LABELS:
        return TEXT_EMAIL_LABELS[key], 'explicit_text_label'

    numeric = re.fullmatch(r'([01])(?:\.0+)?', key)
    if numeric and numeric.group(1) in NUMERIC_EMAIL_LABELS.get(source, {}):
        return NUMERIC_EMAIL_LABELS[source][numeric.group(1)], 'numeric_mapping_unverified'

    if source in SOURCE_INFERRED_LABELS:
        # This is an explicit project policy, not a claim that the source
        # provides verified per-record four-class annotations.
        if not key:
            return SOURCE_INFERRED_LABELS[source], 'source_inferred_unverified'
        if numeric:
            return SOURCE_INFERRED_LABELS[source], 'source_inferred_numeric_unverified'
        return None, 'unrecognized_original_label'

    if key:
        return None, 'unrecognized_original_label'
    return None, 'missing_original_label'
