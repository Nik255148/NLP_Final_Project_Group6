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
    def __init__(self, vocab_size, hidden, dropout, n_classes=len(LABELS)):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMB_DIM, padding_idx=PAD)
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


def train_one(params, data, vocab_size, class_w, device, log_prefix=''):
    set_seed()
    model = BiLSTMClassifier(vocab_size, params['hidden'], params['dropout']).to(device)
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true',
                    help='evaluate on the held-out TEST set (only once, at the end)')
    ap.add_argument('--quick', action='store_true',
                    help='smoke test: small sample, 1 setting, 2 epochs')
    args = ap.parse_args()

    global MAX_EPOCHS, GRID
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    load = lambda n: pd.read_csv(DATA_DIR / f'email_{n}.csv', encoding='utf-8-sig',
                                 keep_default_na=False)
    train, val, test = load('train'), load('validation'), load('test')
    if args.quick:
        train = train.groupby('label').sample(frac=0.08, random_state=SEED)
        val = val.groupby('label').sample(frac=0.3, random_state=SEED)
        MAX_EPOCHS, GRID = 2, GRID[:1]
    eval_df = test if args.final else val
    split_name = 'test' if args.final else 'validation'
    print(f'train {len(train):,} | validation {len(val):,} | evaluating on {split_name}')

    t = time.time()
    train_tok = [tokenize(s) for s in train['text']]
    vocab = build_vocab(train_tok)          # vocabulary from TRAIN only
    data = {'train_ids': encode(train_tok, vocab),
            'train_y': train['label'].map(LABEL2ID).to_numpy(),
            'val_ids': encode([tokenize(s) for s in val['text']], vocab),
            'val_y': val['label'].map(LABEL2ID).to_numpy()}
    print(f'Vocabulary: {len(vocab):,} words (tokenised in {time.time() - t:.0f}s)')

    class_w = torch.tensor(compute_class_weight('balanced', classes=np.arange(len(LABELS)),
                                                y=data['train_y']), dtype=torch.float)
    print('Class weights:', dict(zip(LABELS, class_w.numpy().round(2))))

    # Hyperparameter search on validation macro-F1
    tuning, best = [], None
    for params in GRID:
        t = time.time()
        model, f1, epoch, hist = train_one(params, data, len(vocab), class_w, device,
                                           log_prefix=f"[hidden={params['hidden']}, "
                                                      f"dropout={params['dropout']}]")
        tuning.append({**params, 'best_epoch': epoch, 'val_macro_f1': f1,
                       'minutes': round((time.time() - t) / 60, 1)})
        if best is None or f1 > best['f1']:
            best = {'f1': f1, 'params': params, 'model': model, 'history': hist,
                    'epoch': epoch}
    tuning = pd.DataFrame(tuning).sort_values('val_macro_f1', ascending=False)
    print('\nTuning results:\n' + tuning.round(4).to_string(index=False))

    tag = '_quick' if args.quick else ''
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
             title=f'Email BiLSTM ({split_name} set)')
    pd.DataFrame({'text': eval_df['text'].str[:300], 'true': eval_df['label'], 'pred': pred,
                  'source_dataset': eval_df['source_dataset']}).to_csv(
        RESULTS / 'metrics' / f'{name}_predictions.csv', index=False)
    with open(RESULTS / 'metrics' / f'{name}_settings.json', 'w') as f:
        json.dump({**best['params'], 'best_epoch': best['epoch'], 'max_len': MAX_LEN,
                   'emb_dim': EMB_DIM, 'batch': BATCH, 'lr': LR,
                   'weight_decay': WEIGHT_DECAY, 'vocab_size': len(vocab)}, f, indent=2)


if __name__ == '__main__':
    main()