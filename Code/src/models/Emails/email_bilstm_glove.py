"""FinBuddy email model 2: BiLSTM classifier (4 classes) in PyTorch.

Input:  Code/data/processed/email_{train,validation,test}.csv  (from 06_clean_split_email.py)
Output: Code/models/email_bilstm.pt                 (best weights + vocab + settings)
        Code/results/metrics/email_bilstm_*         (tuning log, per-epoch history, metrics)
        Code/results/figures/email_bilstm_*         (learning curves, confusion matrix)

Pipeline
  1. Tokenise (lowercase words; placeholder tokens like <URL> kept as one token),
     build the vocabulary from TRAIN only, map each email to word ids,
     keep the first MAX_LEN tokens.
  2. Model: Embedding -> 1-layer bidirectional LSTM -> [mean-pool ; max-pool]
     over time -> dropout -> linear layer with 4 outputs.
  3. Loss: cross-entropy with balanced class weights (phishing and
     financial_scam are only ~7% of the data).
  4. Overfitting control: dropout, weight decay, gradient clipping, and early
     stopping on validation macro-F1 (patience 2 epochs, best epoch restored).
  5. Hyperparameter search on the VALIDATION set over hidden size and dropout.
     The best setting is evaluated with eval_utils.evaluate() like the baseline.

Like the TF-IDF baseline, results are on the VALIDATION set by default.
Use the test set once, at the very end:   python email_bilstm.py --final
Quick smoke test on a small sample:        python email_bilstm.py --quick
No GPU? Smaller search (2 settings, 5 epochs): python email_bilstm.py --cpu-grid

Improvement experiments (results are saved under separate names, so the
main BiLSTM results are never overwritten):
  --max-len 500                 read the first 500 tokens instead of 300
  --glove PATH/glove.6B.100d.txt start from pretrained GloVe word vectors
                                (fine-tuned during training)
  --cross-source                ham vs spam only: train on TREC_05, evaluate on
                                SpamAssassin (an email source the model never saw).
                                Uses the hidden/dropout of the saved final model
                                (email_bilstm<_glove>.pt); early stopping on TREC_05
                                validation emails, so the target is never used for tuning.
                                e.g. --glove <file> --cross-source [--final]
  --augmented                   train on email_train_aug.csv (scam emails with
                                normal text added; 07_augment_email_train.py)
  e.g.  python email_bilstm.py --max-len 500 --glove data/glove/glove.6B.100d.txt

A GPU is used automatically when available (about 1-2 min per epoch on a GPU).
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import random
import re
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_utils import evaluate  # noqa: E402

CODE_DIR = next(p for p in Path(__file__).resolve().parents if p.name == 'Code')  # works at any folder depth
DATA_DIR = CODE_DIR / 'data' / 'processed'
MODEL_DIR = CODE_DIR / 'models'
RESULTS = CODE_DIR / 'results'
LABELS = ['ham', 'spam', 'phishing', 'financial_scam']
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}

SEED = 42
MAX_LEN = 300          # tokens kept per email (median email is ~130 words)
MIN_FREQ = 2           # a word must appear >= 2 times in train to get its own id
MAX_VOCAB = 50_000
EMB_DIM = 128
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 1e-5
MAX_EPOCHS = 8
PATIENCE = 2           # stop after 2 epochs without validation improvement

# Hyperparameter grid (tuned on validation macro-F1)
GRID = [{'hidden': h, 'dropout': d} for h in [64, 128] for d in [0.3, 0.5]]

PAD, UNK = 0, 1
TOKEN_RE = re.compile(r"<url>|<email>|<num>|<year>|[a-z0-9]+(?:'[a-z]+)?|[$£€!?%]")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize(text):
    # lowercase words; placeholders <url>, <email>, <num>, <year> stay single tokens
    return TOKEN_RE.findall(text.lower())


def build_vocab(token_lists):
    counts = Counter(tok for toks in token_lists for tok in toks)
    words = [w for w, c in counts.most_common(MAX_VOCAB) if c >= MIN_FREQ]
    vocab = {'<PAD>': PAD, '<UNK>': UNK}
    for w in words:
        vocab[w] = len(vocab)
    return vocab


def load_glove(path, vocab):
    """Build an embedding matrix: GloVe vector for words GloVe knows,
    small random vector otherwise, zeros for padding."""
    vectors = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            word, *vals = line.rstrip().split(' ')
            if word in vocab:
                vectors[word] = np.asarray(vals, dtype=np.float32)
    if not vectors:
        raise ValueError(f'No vocabulary words found in {path}')
    dim = len(next(iter(vectors.values())))
    rng = np.random.default_rng(SEED)
    matrix = rng.normal(0, 0.1, (len(vocab), dim)).astype(np.float32)
    matrix[PAD] = 0
    for word, vec in vectors.items():
        matrix[vocab[word]] = vec
    print(f'GloVe: {len(vectors):,} of {len(vocab):,} vocabulary words found '
          f'({len(vectors) / len(vocab):.0%}), dimension {dim}')
    return torch.tensor(matrix), dim


def encode(token_lists, vocab):
    return [[vocab.get(t, UNK) for t in toks[:MAX_LEN]] or [UNK] for toks in token_lists]


class Batches:
    """Groups emails of similar length into batches so padding stays small."""

    def __init__(self, ids, labels, shuffle):
        self.ids, self.labels, self.shuffle = ids, np.asarray(labels), shuffle

    def __iter__(self):
        order = np.argsort([len(x) for x in self.ids], kind='stable')
        chunks = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
        if self.shuffle:
            random.shuffle(chunks)
        for idx in chunks:
            seqs = [self.ids[i] for i in idx]
            lengths = torch.tensor([len(s) for s in seqs])
            x = torch.full((len(seqs), int(lengths.max())), PAD, dtype=torch.long)
            for row, s in enumerate(seqs):
                x[row, :len(s)] = torch.tensor(s)
            yield x, lengths, torch.tensor(self.labels[idx]), idx

    def __len__(self):
        return (len(self.ids) + BATCH - 1) // BATCH


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, hidden, dropout, n_classes=len(LABELS), pretrained=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMB_DIM, padding_idx=PAD)
        if pretrained is not None:   # GloVe start; still updated during training
            self.embedding.weight.data.copy_(pretrained)
        self.lstm = nn.LSTM(EMB_DIM, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        # mean-pool and max-pool of the 2*hidden BiLSTM outputs are concatenated
        self.out = nn.Linear(4 * hidden, n_classes)

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)       # (B, T, 2H)
        mask = (x[:, :out.size(1)] != PAD).unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        maxp = out.masked_fill(~mask, -1e9).max(1).values
        return self.out(self.dropout(torch.cat([mean, maxp], dim=1)))


def predict(model, batches, device, n):
    model.eval()
    probs = np.zeros((n, len(LABELS)), dtype=np.float32)
    with torch.no_grad():
        for x, lengths, _, idx in batches:
            logits = model(x.to(device), lengths)
            probs[idx] = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


def train_one(params, data, vocab_size, class_w, device, log_prefix='', pretrained=None):
    set_seed()
    model = BiLSTMClassifier(vocab_size, params['hidden'], params['dropout'],
                             n_classes=len(LABELS), pretrained=pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss(weight=class_w.to(device))
    train_b = Batches(data['train_ids'], data['train_y'], shuffle=True)
    val_b = Batches(data['val_ids'], data['val_y'], shuffle=False)

    best_f1, best_state, best_epoch, bad, history = -1, None, 0, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        t, total, seen = time.time(), 0.0, 0
        for x, lengths, y, _ in train_b:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # avoids exploding gradients
            opt.step()
            total += loss.item() * len(y)
            seen += len(y)

        val_prob = predict(model, val_b, device, len(data['val_ids']))
        with torch.no_grad():
            val_loss = nn.functional.nll_loss(
                torch.log(torch.tensor(val_prob).clamp(min=1e-9)),
                torch.tensor(data['val_y']), weight=class_w).item()
        val_f1 = f1_score(data['val_y'], val_prob.argmax(1), average='macro')
        history.append({'epoch': epoch, 'train_loss': total / seen,
                        'val_loss': val_loss, 'val_macro_f1': val_f1})
        print(f'{log_prefix} epoch {epoch}: train loss {total / seen:.4f} | '
              f'val loss {val_loss:.4f} | val macro-F1 {val_f1:.4f} ({time.time() - t:.0f}s)')

        if val_f1 > best_f1:
            best_f1, best_epoch, bad = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f'{log_prefix} early stopping (best epoch {best_epoch})')
                break

    model.load_state_dict(best_state)
    return model, best_f1, best_epoch, pd.DataFrame(history)


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history['epoch'], history['train_loss'], 'o-', label='train')
    ax[0].plot(history['epoch'], history['val_loss'], 'o-', label='validation')
    ax[0].set_title('Weighted cross-entropy loss'); ax[0].set_xlabel('epoch'); ax[0].legend()
    ax[1].plot(history['epoch'], history['val_macro_f1'], 'o-', color='tab:green')
    ax[1].set_title('Validation macro-F1'); ax[1].set_xlabel('epoch')
    fig.suptitle('Email BiLSTM learning curves (best setting)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    global MAX_EPOCHS, GRID, MAX_LEN, EMB_DIM, LABELS, LABEL2ID
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true',
                    help='evaluate on the held-out TEST set (only once, at the end)')
    ap.add_argument('--quick', action='store_true',
                    help='smoke test: small sample, 1 setting, 2 epochs')
    ap.add_argument('--max-len', type=int, default=300,
                    help='tokens kept per email (default 300)')
    ap.add_argument('--glove', type=str, default=None,
                    help='path to a GloVe .txt file, e.g. glove.6B.100d.txt')
    ap.add_argument('--augmented', action='store_true',
                    help='train on email_train_aug.csv (adversarial augmentation)')
    ap.add_argument('--cross-source', action='store_true',
                    help='ham/spam only: train on TREC_05, evaluate on SpamAssassin')
    ap.add_argument('--cpu-grid', action='store_true',
                    help='smaller search for CPU-only machines: hidden=128, '
                         'dropout 0.3 vs 0.5, at most 5 epochs')
    args = ap.parse_args()

    MAX_LEN = args.max_len
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    load = lambda n: pd.read_csv(DATA_DIR / f'email_{n}.csv', encoding='utf-8-sig',
                                 keep_default_na=False)
    train = load('train_aug' if args.augmented else 'train')
    val, test = load('validation'), load('test')
    if args.quick:
        train = train.groupby('label').sample(frac=0.08, random_state=SEED)
        val = val.groupby('label').sample(frac=0.3, random_state=SEED)
        MAX_EPOCHS, GRID = 2, GRID[:1]
    if args.cpu_grid:
        MAX_EPOCHS, GRID = 5, [{'hidden': 128, 'dropout': d} for d in [0.3, 0.5]]
    eval_df = test if args.final else val
    split_name = 'test' if args.final else 'validation'
    if args.cross_source:
        # 2-class task; settings of the final 4-class model (no tuning on the target source)
        LABELS = ['ham', 'spam']
        LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
        hamspam = lambda d: d[d['label'].isin(LABELS)]
        train = hamspam(train[train['source_dataset'] == 'TREC_05'])
        val = hamspam(val[val['source_dataset'] == 'TREC_05'])           # early stopping only
        eval_df = hamspam(eval_df[eval_df['source_dataset'] == 'SpamAssassin'])
        base = MODEL_DIR / ('email_bilstm' + ('_glove' if args.glove else '')
                            + ('_aug' if args.augmented else '') + '.pt')
        if base.is_file():
            ck = torch.load(base, map_location='cpu')
            GRID = [dict(ck['params'])]
            print(f'Settings from {base.name}: {GRID[0]}')
        else:
            GRID = [{'hidden': 128, 'dropout': 0.3}]
            print(f'{base.name} not found, using {GRID[0]}')
        split_name = f'SpamAssassin {split_name}'
    print(f'train {len(train):,} | validation {len(val):,} | evaluating on {split_name}')

    t = time.time()
    train_tok = [tokenize(s) for s in train['text']]
    vocab = build_vocab(train_tok)          # vocabulary from TRAIN only
    data = {'train_ids': encode(train_tok, vocab),
            'train_y': train['label'].map(LABEL2ID).to_numpy(),
            'val_ids': encode([tokenize(s) for s in val['text']], vocab),
            'val_y': val['label'].map(LABEL2ID).to_numpy()}
    print(f'Vocabulary: {len(vocab):,} words, max length {MAX_LEN} tokens '
          f'(tokenised in {time.time() - t:.0f}s)')
    pretrained = None
    if args.glove:
        pretrained, EMB_DIM = load_glove(args.glove, vocab)

    class_w = torch.tensor(compute_class_weight('balanced', classes=np.arange(len(LABELS)),
                                                y=data['train_y']), dtype=torch.float)
    print('Class weights:', dict(zip(LABELS, class_w.numpy().round(2))))

    # Hyperparameter search on validation macro-F1
    tuning, best = [], None
    for params in GRID:
        t = time.time()
        model, f1, epoch, hist = train_one(params, data, len(vocab), class_w, device,
                                           log_prefix=f"[hidden={params['hidden']}, "
                                                      f"dropout={params['dropout']}]",
                                           pretrained=pretrained)
        tuning.append({**params, 'best_epoch': epoch, 'val_macro_f1': f1,
                       'minutes': round((time.time() - t) / 60, 1)})
        if best is None or f1 > best['f1']:
            best = {'f1': f1, 'params': params, 'model': model, 'history': hist,
                    'epoch': epoch}
    tuning = pd.DataFrame(tuning).sort_values('val_macro_f1', ascending=False)
    print('\nTuning results:\n' + tuning.round(4).to_string(index=False))

    # separate file names per experiment so nothing gets overwritten
    tag = ('_quick' if args.quick else '') \
        + (f'_len{MAX_LEN}' if MAX_LEN != 300 else '') \
        + ('_glove' if args.glove else '') \
        + ('_aug' if args.augmented else '') \
        + ('_cross_source' if args.cross_source else '')
    (RESULTS / 'metrics').mkdir(parents=True, exist_ok=True)
    (RESULTS / 'figures').mkdir(parents=True, exist_ok=True)
    tuning.to_csv(RESULTS / 'metrics' / f'email_bilstm{tag}_tuning.csv', index=False)
    best['history'].to_csv(RESULTS / 'metrics' / f'email_bilstm{tag}_history.csv', index=False)
    plot_history(best['history'], RESULTS / 'figures' / f'email_bilstm{tag}_learning_curves.png')

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': best['model'].state_dict(), 'vocab': vocab,
                'params': best['params'], 'best_epoch': best['epoch'], 'labels': LABELS,
                'max_len': MAX_LEN, 'emb_dim': EMB_DIM},
               MODEL_DIR / f'email_bilstm{tag}.pt')
    print(f"\nBest: {best['params']} (epoch {best['epoch']}), "
          f"saved to {MODEL_DIR / f'email_bilstm{tag}.pt'}")

    # Evaluate best model with the shared evaluation function
    eval_ids = encode([tokenize(s) for s in eval_df['text']], vocab)
    eval_y = eval_df['label'].map(LABEL2ID).to_numpy()
    prob = predict(best['model'], Batches(eval_ids, eval_y, shuffle=False), device,
                   len(eval_ids))
    pred = np.array(LABELS)[prob.argmax(1)]
    name = f"email_bilstm{tag}" + ('_TEST' if args.final else '_val')
    evaluate(eval_df['label'].to_numpy(), pred, prob, LABELS, name, RESULTS,
             title=(f'BiLSTM: train TREC_05 -> {split_name}' if args.cross_source
                    else f'Email BiLSTM ({split_name} set)'))
    pd.DataFrame({'text': eval_df['text'].str[:300], 'true': eval_df['label'], 'pred': pred,
                  'source_dataset': eval_df['source_dataset']}).to_csv(
        RESULTS / 'metrics' / f'{name}_predictions.csv', index=False)
    with open(RESULTS / 'metrics' / f'{name}_settings.json', 'w') as f:
        json.dump({**best['params'], 'best_epoch': best['epoch'], 'max_len': MAX_LEN,
                   'emb_dim': EMB_DIM, 'batch': BATCH, 'lr': LR,
                   'weight_decay': WEIGHT_DECAY, 'vocab_size': len(vocab),
                   'glove': args.glove}, f, indent=2)


if __name__ == '__main__':
    main()
