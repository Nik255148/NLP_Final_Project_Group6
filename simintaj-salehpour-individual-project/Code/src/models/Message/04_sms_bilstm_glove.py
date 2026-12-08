import copy
import random
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

if __package__:
    from . import config
else:
    import config

LABELS = config.LABELS
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
LABEL_IDS = list(range(len(LABELS)))
METRICS_DIR = config.METRICS_DIR / 'bilstm_glove'
FIGURES_DIR = config.FIGURES_DIR / 'bilstm_glove'

MAX_VOCAB_SIZE = 20000
MAX_LENGTH = 100
MIN_FREQ = 2
EMBEDDING_DIM = 100
FREEZE_EMBEDDINGS = False
HIDDEN_DIM = 128
NUM_LAYERS = 1
DROPOUT = 0.4
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 15
PATIENCE = 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed():
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.SEED)


def tokenize(text):
    return re.findall(r'https?://\S+|www\.\S+|\w+|[^\w\s]', text.lower(), flags=re.UNICODE)


def build_vocab(texts):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for token, count in counts.most_common():
        if count < MIN_FREQ:
            continue
        if len(vocab) >= MAX_VOCAB_SIZE:
            break
        vocab[token] = len(vocab)
    return vocab


def load_glove_embeddings(vocab):
    if not config.GLOVE_PATH.is_file():
        raise FileNotFoundError(f'GloVe file not found: {config.GLOVE_PATH}')

    # Initialize unmatched tokens randomly and keep padding at zero.
    rng = np.random.default_rng(config.SEED)
    matrix = rng.normal(0.0, 0.1, (len(vocab), EMBEDDING_DIM)).astype(np.float32)
    matrix[vocab['<PAD>']] = 0.0
    matched = set()

    with config.GLOVE_PATH.open('r', encoding='utf-8') as file:
        for line in file:
            parts = line.rstrip().split(' ')
            if len(parts) != EMBEDDING_DIM + 1:
                continue
            word = parts[0]
            if word not in vocab or word in ('<PAD>', '<UNK>'):
                continue
            matrix[vocab[word]] = np.asarray(parts[1:], dtype=np.float32)
            matched.add(word)

    total = len(vocab) - 2
    coverage = len(matched) / total if total else 0.0
    stats = {'matched_tokens': len(matched), 'eligible_tokens': total,
             'unmatched_tokens': total - len(matched), 'coverage': coverage}
    print(f'GloVe coverage: {len(matched):,}/{total:,} ({coverage:.2%})')
    return torch.tensor(matrix, dtype=torch.float32), stats


def encode_text(text, vocab, max_length):
    ids = [vocab.get(token, vocab['<UNK>']) for token in tokenize(text)[:max_length]]
    if not ids:
        ids = [vocab['<UNK>']]
    length = len(ids)
    ids += [vocab['<PAD>']] * (max_length - length)
    return ids, length


class SMSDataset(Dataset):
    def __init__(self, dataframe, vocab, max_length):
        self.texts = dataframe['text'].tolist()
        self.labels = dataframe['label'].map(LABEL_TO_ID).tolist()
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids, length = encode_text(self.texts[idx], self.vocab, self.max_length)
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(length, dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.long))


class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, embedding_weights, hidden_dim, num_layers, num_classes, dropout):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            embedding_weights, freeze=FREEZE_EMBEDDINGS, padding_idx=0
        )
        embedding_dim = embedding_weights.shape[1]
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids, lengths):
        outputs, _ = self.lstm(self.embedding(input_ids))
        scores = self.attention(outputs).squeeze(-1)
        # Ignore padding in the attention weights.
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        mask = positions < lengths.unsqueeze(1).to(input_ids.device)
        weights = torch.softmax(scores.masked_fill(~mask, -1e9), dim=1)
        context = (outputs * weights.unsqueeze(-1)).sum(dim=1)
        return self.fc(self.dropout(context))


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0
    y_true, y_pred = [], []
    with torch.set_grad_enabled(training):
        for ids, lengths, labels in loader:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad()
            outputs = model(ids, lengths)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(outputs.argmax(dim=1).cpu().numpy())
    metrics = {
        'loss': total_loss / len(loader.dataset),
        'macro_f1': f1_score(y_true, y_pred, labels=LABEL_IDS, average='macro', zero_division=0),
        'accuracy': accuracy_score(y_true, y_pred)
    }
    return metrics, np.array(y_true), np.array(y_pred)


def save_figures(history, best_epoch, cm, classes):
    sns.set_theme(style='whitegrid')
    for metric, label, filename in [('loss', 'Loss', 'loss_curves.png'),
                                    ('macro_f1', 'Macro-F1', 'f1_curves.png'),
                                    ('accuracy', 'Accuracy', 'accuracy_curves.png')]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history['epoch'], history[f'train_{metric}'], marker='o', label='Training')
        ax.plot(history['epoch'], history[f'val_{metric}'], marker='s', label='Validation')
        ax.axvline(best_epoch, color='gray', linestyle='--', label=f'Best epoch: {best_epoch}')
        ax.set(title=f'BiLSTM + GloVe + Attention - {label}', xlabel='Epoch', ylabel=label)
        ax.set_xticks(history['epoch'])
        if metric != 'loss':
            ax.set_ylim(0, 1.05)
        ax.legend()
        fig.savefig(FIGURES_DIR / filename, dpi=config.FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set(title='BiLSTM + GloVe + Attention - Validation Confusion Matrix',
           xlabel='Predicted Label', ylabel='Actual Label')
    fig.savefig(FIGURES_DIR / 'confusion_matrix.png', dpi=config.FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)

    ax = classes[['precision', 'recall', 'f1-score']].plot.bar(figsize=(9, 5), rot=0)
    ax.set(title='BiLSTM + GloVe + Attention - Class-Level Performance', ylabel='Score', ylim=(0, 1.05))
    ax.figure.savefig(FIGURES_DIR / 'class_metrics.png', dpi=config.FIGURE_DPI, bbox_inches='tight')
    plt.close(ax.figure)


def main():
    set_seed()
    for folder in [config.MODEL_DIR, METRICS_DIR, FIGURES_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(config.TRAIN_PATH)
    val = pd.read_csv(config.VAL_PATH)
    for df in [train, val]:
        df['text'] = df['text'].fillna('').astype(str)
        if not df['label'].isin(LABELS).all():
            raise ValueError('Invalid dataset labels.')
    print(f'Device: {DEVICE}\nTraining samples: {len(train):,}\nValidation samples: {len(val):,}')

    vocab = build_vocab(train['text'])
    print(f'Vocabulary size: {len(vocab):,}')
    embedding_weights, coverage = load_glove_embeddings(vocab)
    train_loader = DataLoader(SMSDataset(train, vocab, MAX_LENGTH), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SMSDataset(val, vocab, MAX_LENGTH), batch_size=BATCH_SIZE, shuffle=False)
    model = BiLSTMAttentionClassifier(embedding_weights, HIDDEN_DIM, NUM_LAYERS,
                             len(LABELS), DROPOUT).to(DEVICE)
    counts = train['label'].value_counts().reindex(LABELS)
    if counts.isna().any() or (counts == 0).any():
        raise ValueError('All four classes must be present in training data.')
    weights = np.sqrt(len(train) / (len(LABELS) * counts.values))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    best_f1, best_epoch, best_state, wait = -1, 0, None, 0
    for epoch in range(1, EPOCHS + 1):
        train_metrics, _, _ = run_epoch(model, train_loader, criterion, optimizer)
        val_metrics, _, _ = run_epoch(model, val_loader, criterion)
        history.append({'epoch': epoch,
                        **{f'train_{k}': v for k, v in train_metrics.items()},
                        **{f'val_{k}': v for k, v in val_metrics.items()}})
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {train_metrics['loss']:.4f} | "
              f"Train F1: {train_metrics['macro_f1']:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
              f"Val F1: {val_metrics['macro_f1']:.4f}")
        if val_metrics['macro_f1'] > best_f1:
            best_f1 = val_metrics['macro_f1']
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f'Early stopping at epoch {epoch}.')
                break

    model.load_state_dict(best_state)
    final, y_true, y_pred = run_epoch(model, val_loader, criterion)
    metrics = pd.DataFrame([{'model': 'BiLSTM + GloVe + Attention', 'best_epoch': best_epoch,
                             'accuracy': final['accuracy'], 'macro_f1': final['macro_f1'],
                             'weighted_f1': f1_score(y_true, y_pred, labels=LABEL_IDS,
                                                     average='weighted', zero_division=0),
                             'validation_loss': final['loss']}])
    report = classification_report(y_true, y_pred, labels=LABEL_IDS, target_names=LABELS,
                                   output_dict=True, zero_division=0)
    classes = pd.DataFrame(report).T.loc[LABELS].copy()
    classes.index.name = 'label'
    classes['support'] = classes['support'].astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=LABEL_IDS), index=LABELS, columns=LABELS)
    cm.index.name, cm.columns.name = 'actual', 'predicted'
    history = pd.DataFrame(history)
    metrics.to_csv(METRICS_DIR / 'validation_metrics.csv', index=False)
    history.to_csv(METRICS_DIR / 'training_history.csv', index=False)
    pd.DataFrame([coverage]).to_csv(METRICS_DIR / 'embedding_coverage.csv', index=False)
    classes.to_csv(METRICS_DIR / 'class_metrics.csv')
    cm.to_csv(METRICS_DIR / 'confusion_matrix.csv')
    torch.save({'model_state_dict': model.state_dict(), 'vocab': vocab, 'labels': LABELS,
                'max_length': MAX_LENGTH, 'embedding_dim': EMBEDDING_DIM, 'hidden_dim': HIDDEN_DIM,
                'num_layers': NUM_LAYERS, 'dropout': DROPOUT,
                'freeze_embeddings': FREEZE_EMBEDDINGS, 'best_epoch': best_epoch,
                'validation_macro_f1': final['macro_f1']}, config.GLOVE_BILSTM_PATH)
    save_figures(history, best_epoch, cm, classes)
    print(metrics.to_string(index=False))
    print(classes.round(4))
    print(cm)
    for folder, name in [('logreg', 'Logistic Regression'), ('bilstm', 'BiLSTM + Attention')]:
        baseline_path = config.METRICS_DIR / folder / 'validation_metrics.csv'
        if baseline_path.exists():
            baseline = pd.read_csv(baseline_path)['macro_f1'].iloc[0]
            print(f"Macro-F1 difference from {name}: {final['macro_f1'] - baseline:+.4f}")
    print(f'Model saved to: {config.GLOVE_BILSTM_PATH}')
    print(f'Metrics: {METRICS_DIR}\nFigures: {FIGURES_DIR}')


if __name__ == '__main__':
    main()
