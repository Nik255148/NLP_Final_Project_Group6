"""FinBuddy email inference API for the app and explainability scripts.

Same interface as src/models/Message/predict.py (the SMS one):

    from predict import predict, predict_proba
    predict('Subject: Verify your account . Dear customer, click <URL> ...', 'bert')
    # {'model': 'bert', 'label': 'phishing', 'confidence': 0.98,
    #  'probabilities': {'ham': ..., 'spam': ..., 'phishing': ..., 'financial_scam': ...}}

The email is cleaned exactly as in training (06_clean_split_email.py): subject + body only,
URLs / email addresses / long numbers / years replaced by <URL> <EMAIL> <NUM> <YEAR>.
A pasted email may start with header lines (Subject:, From:, To:, Date:); the subject is
kept and the other headers are dropped, like in training.

Models: logreg (TF-IDF + LR), bilstm, glove (BiLSTM + GloVe), bert (DistilBERT).
Augmented versions (trained to resist the benign-text attack): logreg_aug, glove_aug, bert_aug.
Only logreg needs no PyTorch.

Command line (from this folder):
    python predict.py --text "Dear friend, I am a barrister ..." --model bert
    python predict.py --text "..." --subject "Urgent proposal" --model all
"""
from email.header import decode_header, make_header
from functools import lru_cache
from pathlib import Path
import argparse
import json
import re
import warnings

import numpy as np

CODE_DIR = next(p for p in Path(__file__).resolve().parents if p.name == 'Code')
MODEL_DIR = CODE_DIR / 'models'
LABELS = ('ham', 'spam', 'phishing', 'financial_scam')
MODELS = ('logreg', 'bilstm', 'glove', 'bert')
AUG_MODELS = ('logreg_aug', 'glove_aug', 'bert_aug')
MODEL_FILES = {
    'logreg': MODEL_DIR / 'email_tfidf_logreg.joblib',
    'logreg_aug': MODEL_DIR / 'email_tfidf_logreg_aug.joblib',
    'bilstm': MODEL_DIR / 'email_bilstm.pt',
    'glove': MODEL_DIR / 'email_bilstm_glove.pt',
    'glove_aug': MODEL_DIR / 'email_bilstm_glove_aug.pt',
    'bert': MODEL_DIR / 'email_bert',
    'bert_aug': MODEL_DIR / 'email_bert_aug',
}
BATCH_SIZE = 32
TFIDF_MAX_CHARS = 10_000     # 02_email_tfidf_lr.py: MAX_CHARS

# ---------------------------------------------------------------- cleaning
# Copied from src/preprocessing/06_clean_split_email.py; keep the two in step.
URL_RE = re.compile(r'(https?://\S+|www\.\S+)', re.I)
EMAIL_RE = re.compile(r'\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b')
NUM_RE = re.compile(r'\+?\d[\d\-\s().]{6,}\d')
YEAR_RE = re.compile(r'\b(19[89]\d|20[0-3]\d)\b')
JUNK_RE = re.compile(r'\b[A-Za-z0-9+/=_-]{30,}\b')
SPACE_RE = re.compile(r'\s+')
HEADER_RE = re.compile(r'^(subject|from|to|cc|bcc|date|reply-to|sent)\s*:(.*)$', re.I)


def decode_subject(subject):
    if '=?' not in subject:
        return subject
    try:
        return str(make_header(decode_header(subject)))
    except Exception:
        return subject


def split_headers(text):
    """Pull 'Subject: ...' off the top of a pasted email and drop From/To/Date lines."""
    lines = text.strip().splitlines()
    subject = ''
    while lines:
        m = HEADER_RE.match(lines[0].strip())
        if not m:
            break
        if m.group(1).lower() == 'subject':
            subject = m.group(2).strip()
        lines.pop(0)
    return subject, '\n'.join(lines)


def clean_text(subject, body):
    text = f'{decode_subject(subject)} . {body}'
    text = URL_RE.sub(' <URL> ', text)
    text = EMAIL_RE.sub(' <EMAIL> ', text)
    text = NUM_RE.sub(' <NUM> ', text)
    text = YEAR_RE.sub(' <YEAR> ', text)
    text = JUNK_RE.sub(' ', text)
    return SPACE_RE.sub(' ', text).strip()


def prepare(text, subject=''):
    """Raw email -> model input (do not apply twice: see predict_proba(clean=False))."""
    if not subject:
        subject, text = split_headers(text)
    return clean_text(subject, text)


# ---------------------------------------------------------------- BiLSTM
# Same layers as BiLSTMClassifier in email_bilstm.py / email_bilstm_glove.py, with the
# embedding size taken from the checkpoint (128, or 100 for GloVe).
TOKEN_RE = re.compile(r"<url>|<email>|<num>|<year>|[a-z0-9]+(?:'[a-z]+)?|[$£€!?%]")
PAD, UNK = 0, 1


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def _bilstm_class():
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    class BiLSTMClassifier(nn.Module):
        def __init__(self, vocab_size, emb_dim, hidden, dropout, n_classes):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
            self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
            self.dropout = nn.Dropout(dropout)
            self.out = nn.Linear(4 * hidden, n_classes)

        def forward(self, x, lengths):
            emb = self.dropout(self.embedding(x))
            packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True,
                                          enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = pad_packed_sequence(out, batch_first=True)
            mask = (x[:, :out.size(1)] != PAD).unsqueeze(-1)
            mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            maxp = out.masked_fill(~mask, -1e9).max(1).values
            return self.out(self.dropout(torch.cat([mean, maxp], dim=1)))

    return BiLSTMClassifier


# ---------------------------------------------------------------- loading

@lru_cache(maxsize=4)
def load_model(name):
    """Return (model, labels in model order, extra) for one model name."""
    if name not in MODEL_FILES:
        raise ValueError(f'Unknown model: {name}. Choose from {", ".join(MODEL_FILES)}')
    path = MODEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f'Model file not found: {path}')

    if name.startswith('logreg'):
        import joblib
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')          # scikit-learn version warnings
            model = joblib.load(path)
        _fix_old_sklearn(model)
        return model, [str(c).lower() for c in model.classes_], None

    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name.startswith('bert'):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True).to(device).eval()
        labels = [str(model.config.id2label[i]).lower() for i in range(model.config.num_labels)]
        cfg_file = path / 'finbuddy_config.json'
        cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        return model, labels, (tokenizer, device, cfg)

    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    state = ckpt['state_dict']
    vocab_size, emb_dim = state['embedding.weight'].shape
    model = _bilstm_class()(vocab_size, emb_dim, ckpt['params']['hidden'],
                            ckpt['params']['dropout'], len(ckpt['labels']))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), list(ckpt['labels']), (ckpt['vocab'], ckpt['max_len'], device)


def _fix_old_sklearn(pipe):
    """Models saved with scikit-learn >= 1.8 have no `multi_class`, which older versions
    read in predict_proba. 'auto' gives the same result as the saving version."""
    clf = pipe.steps[-1][1]
    for est in [*getattr(clf, 'estimators_', []), clf]:
        if type(est).__name__ == 'LogisticRegression' and not hasattr(est, 'multi_class'):
            est.multi_class = 'auto'


# ---------------------------------------------------------------- prediction

def predict_proba(texts, model_name='bert', clean=True):
    """Return an (n_emails, 4) array in LABELS order. Empty strings are allowed for explainers.
    Raw emails are cleaned first; pass clean=False for text that is already cleaned
    (the 'text' column of email_*.csv, or LIME samples of cleaned text)."""
    texts = [texts] if isinstance(texts, str) else list(texts)
    if any(not isinstance(t, str) for t in texts):
        raise ValueError('All emails must be strings.')
    model, labels, extra = load_model(model_name)
    if len(labels) != len(LABELS) or set(labels) != set(LABELS):
        raise ValueError(f'Unexpected model labels: {labels}')
    if not texts:
        return np.empty((0, len(LABELS)))
    if clean:
        texts = [prepare(t) for t in texts]

    if model_name.startswith('logreg'):
        scores = model.predict_proba([t[:TFIDF_MAX_CHARS] for t in texts])
    else:
        import torch
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), BATCH_SIZE):
                batch = texts[start:start + BATCH_SIZE]
                if model_name.startswith('bert'):
                    tokenizer, device, cfg = extra
                    ids = [_head_tail_ids(t, tokenizer, cfg) for t in batch]
                    width = max(map(len, ids))
                    pad = tokenizer.pad_token_id or 0
                    input_ids = torch.tensor([s + [pad] * (width - len(s)) for s in ids], device=device)
                    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in ids], device=device)
                    logits = model(input_ids=input_ids, attention_mask=mask).logits
                else:
                    vocab, max_len, device = extra
                    ids = [[vocab.get(t, UNK) for t in tokenize(text)[:max_len]] or [UNK]
                           for text in batch]
                    lengths = torch.tensor([len(s) for s in ids])
                    x = torch.full((len(ids), int(lengths.max())), PAD, dtype=torch.long)
                    for row, s in enumerate(ids):
                        x[row, :len(s)] = torch.tensor(s)
                    logits = model(x.to(device), lengths)
                batches.append(logits.float().softmax(dim=-1).cpu().numpy())
        scores = np.concatenate(batches)

    scores = scores[:, [labels.index(label) for label in LABELS]]
    if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Invalid model probabilities.')
    return scores


def _head_tail_ids(text, tokenizer, cfg):
    """Truncation used in training (03_email_bert.py): keep the first 3/4 and the last 1/4
    of the token budget, so the end of a long email (links, 'send your bank details') counts."""
    max_len, head_frac, char_cap = cfg.get('max_len', 256), cfg.get('head_frac', 0.75), cfg.get('char_cap', 20_000)
    start = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    end = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    if len(text) > char_cap:
        text = text[:char_cap * 3 // 4] + ' ' + text[-char_cap // 4:]
    # verbose=False: the "longer than 512" warning is wrong here, the cut happens below
    seq = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)['input_ids']
    budget = max_len - 2
    if len(seq) > budget:
        n_head = int(budget * head_frac)
        seq = seq[:n_head] + seq[-(budget - n_head):]
    return [start] + seq + [end]


def predict(text, model_name='bert', subject=''):
    """Return a JSON-compatible prediction with uncalibrated confidence."""
    if not isinstance(text, str) or not (text.strip() or subject.strip()):
        raise ValueError('Enter a non-empty email.')
    if subject:
        text = f'Subject: {subject}\n{text}'
    scores = predict_proba([text], model_name)[0]
    index = int(scores.argmax())
    return {'model': model_name, 'label': LABELS[index],
            'confidence': float(scores[index]),
            'probabilities': dict(zip(LABELS, map(float, scores)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--text', required=True, help='email body (may start with Subject: ...)')
    parser.add_argument('--subject', default='')
    parser.add_argument('--model', choices=(*MODEL_FILES, 'all'), default='bert')
    args = parser.parse_args()
    names = MODELS if args.model == 'all' else (args.model,)
    results = [predict(args.text, name, args.subject) for name in names]
    print(json.dumps(results if args.model == 'all' else results[0], indent=2))


if __name__ == '__main__':
    main()
