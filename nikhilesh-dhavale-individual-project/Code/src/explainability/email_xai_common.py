"""Shared settings for the email explainability scripts (04-06).

Mirrors the SMS explainability (01_sms_lime.py, 02_sms_shap.py, 03_compare_explanations.py):
same example selection (2 correct + 2 wrong per class), same LIME/SHAP settings, same output
files, saved under results/email/ instead of results/message/.

Models are called through src/models/Emails/predict.py (Aditya's inference API), with
clean=False because the email_test.csv `text` column is already cleaned.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

CODE_DIR = next(p for p in Path(__file__).resolve().parents if p.name == 'Code')
sys.path.insert(0, str(CODE_DIR / 'src' / 'models' / 'Emails'))
import predict as email_predict  # noqa: E402  (predict_proba, load_model, LABELS)

TEST_PATH = CODE_DIR / 'data' / 'processed' / 'email_test.csv'
RESULTS_DIR = CODE_DIR / 'results' / 'email'
LABELS = list(email_predict.LABELS)          # ham, spam, phishing, financial_scam
SEED = 42
FIGURE_DPI = 300
EXAMPLES_PER_GROUP = 2                      # per (true class, correct / wrong) like SMS

# Emails are much longer than SMS. Only emails the model reads in full are explained
# (BERT keeps 254 word pieces; head/tail truncation would hide the middle), so every word
# that gets a weight was actually seen by the model and the bar charts stay readable.
MIN_TOKENS, MAX_TOKENS = 15, 254

# Words that identify a SOURCE corpus rather than a scam (found in the TF-IDF top words):
# used to check whether explanations rely on dataset artifacts.
# Enron (TREC_05 ham) names/places and Nazario's monkey.org domain. Placeholders such as
# <URL> are NOT clues: links are a real phishing signal.
SOURCE_CLUES = {'enron', 'houston', 'ect', 'hou', 'ena', 'kaminski', 'vince', 'kitchen',
                'louise', 'dasovich', 'shirley', 'crenshaw', 'monkey'}


def dirs(method, model):
    """results/email/{metrics,figures}/explainability/<method>[_<model>]."""
    sub = method if model == 'bert' else f'{method}_{model}'
    metrics = RESULTS_DIR / 'metrics' / 'explainability' / sub
    figures = RESULTS_DIR / 'figures' / 'explainability' / sub
    metrics.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return metrics, figures


def proba(texts, model):
    return email_predict.predict_proba(list(texts), model, clean=False)


def text_length(texts, model):
    """Length in the unit the model reads: word pieces for BERT, words otherwise."""
    if model.startswith('bert'):
        tokenizer = email_predict.load_model(model)[2][0]
        return np.array([len(tokenizer(t, add_special_tokens=False, verbose=False)['input_ids'])
                         for t in texts])
    return np.array([len(t.split()) for t in texts])


def load_test():
    return pd.read_csv(TEST_PATH, encoding='utf-8-sig', keep_default_na=False)


def select_examples(test, model):
    """2 correct + 2 wrong predictions per true class (seeded), among emails of readable length.
    sample_id = row number in email_test.csv."""
    lengths = text_length(test['text'].tolist(), model)
    pool = test[(lengths >= MIN_TOKENS) & (lengths <= MAX_TOKENS)].copy()
    print(f'Candidate emails ({MIN_TOKENS}-{MAX_TOKENS} tokens): {len(pool):,} of {len(test):,}')
    probs = proba(pool['text'], model)
    pool['sample_id'] = pool.index
    pool['true_label'] = pool['label']
    pool['predicted_label'] = np.array(LABELS)[probs.argmax(1)]
    pool['confidence'] = probs.max(1)
    pool['correct'] = pool.true_label == pool.predicted_label
    selected = []
    for label in LABELS:
        for correct in (True, False):
            group = pool[(pool.true_label == label) & (pool.correct == correct)]
            selected.append(group.sample(n=min(EXAMPLES_PER_GROUP, len(group)),
                                         random_state=SEED))
    out = pd.concat(selected, ignore_index=True)
    return out[['sample_id', 'true_label', 'predicted_label', 'confidence', 'correct',
                'source_dataset']]
