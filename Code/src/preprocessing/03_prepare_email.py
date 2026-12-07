"""Merge four configured email sources into ONE CSV: email_multiclass.csv.

Only known, nonconflicting labels are retained. Label provenance is saved:
'numeric_mapping_unverified' and 'source_inferred_unverified' are NOT verified
per-email ground truth. Do not train on them without source verification.
"""
import pandas as pd
from config import (EMAIL_SOURCES, EMAIL_OUTPUT, EMAIL_LABELS, URL_RE,
                    read_source, find_column, get_text_column, email_label,
                    text_hash, save_one)

BODY_COLUMNS = ('body', 'email_body', 'message', 'text', 'content', 'email_text')
LABEL_COLUMNS = ('label', 'class', 'category', 'type', 'target')


def load_source(source, path):
    df = read_source(path)
    if find_column(df, *BODY_COLUMNS) is None:
        raise ValueError(f'{path.name}: missing email body column')
    # Some source corpora have no per-message label; source inference is flagged.
    label_col = find_column(df, *LABEL_COLUMNS)
    if label_col is None and source not in ('Nazario', 'Nigerian_Fraud'):
        raise ValueError(f'{path.name}: missing label column')
    original_label = get_text_column(df, *LABEL_COLUMNS)
    labels = original_label.map(lambda x: email_label(x, source))
    part = pd.DataFrame({
        'subject': get_text_column(df, 'subject', 'email_subject'),
        'body': get_text_column(df, *BODY_COLUMNS),
        'sender': get_text_column(df, 'sender', 'from', 'from_address'),
        'receiver': get_text_column(df, 'receiver', 'to', 'recipient'),
        'date': get_text_column(df, 'date', 'sent_date', 'timestamp'),
        'urls': get_text_column(df, 'urls', 'url', 'links'),
        'original_label': original_label,
        'label': labels.map(lambda x: x[0]),
        'label_status': labels.map(lambda x: x[1]),
        'source_dataset': source,
        'source_row': df.index,
    })
    part['body_hash'] = part['body'].map(text_hash)
    blank = part['body'].str.strip().eq('')
    part = part.loc[~blank].copy()
    needs_urls = part['urls'].eq('')
    part.loc[needs_urls, 'urls'] = part.loc[needs_urls, 'body'].map(
        lambda text: ' | '.join(dict.fromkeys(URL_RE.findall(text))))
    print(f'{source}: {len(df):,} input; {blank.sum():,} empty bodies; '
          f'{part["label"].isna().sum():,} unresolved labels')
    return part


def main():
    parts = [load_source(name, path) for name, path in EMAIL_SOURCES.items()]
    merged = pd.concat(parts, ignore_index=True)
    print(f'Total usable email rows: {len(merged):,}')

    # Conflict groups are excluded in full; do not arbitrarily choose a label.
    known = merged.loc[merged['label'].notna()]
    distinct = known.groupby('body_hash')['label'].nunique()
    conflict_hashes = set(distinct[distinct > 1].index)
    print(f'Contradictory duplicate-body groups excluded: {len(conflict_hashes):,}')
    merged = merged.loc[~merged['body_hash'].isin(conflict_hashes)].copy()

    # For identical bodies, favor recognized labels and explicit provenance.
    rank = {'explicit_text_label': 0, 'numeric_mapping_unverified': 1,
            'source_inferred_unverified': 2,
            'source_inferred_numeric_unverified': 2}
    merged['_rank'] = merged['label_status'].map(rank).fillna(3)
    metadata = ['subject', 'sender', 'receiver', 'date', 'urls']
    merged['_richness'] = merged[metadata].fillna('').ne('').sum(axis=1)
    merged = merged.sort_values(['_rank', '_richness'],
                                ascending=[True, False], kind='stable')
    unique = merged.drop_duplicates('body_hash', keep='first')
    print(f'Unique email bodies: {len(unique):,}')
    unresolved = unique['label'].isna().sum()
    print(f'Unresolved unique bodies excluded: {unresolved:,}')
    final = unique.loc[unique['label'].isin(EMAIL_LABELS)].copy()
    final = final.drop(columns=['_rank', '_richness']).reset_index(drop=True)
    assert final['body_hash'].is_unique
    print('Class counts:\n' + final['label'].value_counts().reindex(
        ['ham', 'spam', 'phishing', 'financial_scam'], fill_value=0).to_string())
    print('Label provenance:\n' + final['label_status'].value_counts().to_string())
    print('WARNING: Numeric ham/spam mappings and source-inferred scam/phishing labels')
    print('are provisional. Verify source documentation and independently label a test set.')
    save_one(final, EMAIL_OUTPUT)


if __name__ == '__main__':
    main()
