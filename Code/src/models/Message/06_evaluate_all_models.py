"""Evaluate the four saved SMS models without fitting on test data."""
import re

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

if __package__:
    from . import config
else:
    import config

LABELS = config.LABELS
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 64
METRICS_DIR = config.METRICS_DIR / 'test'
FIGURES_DIR = config.FIGURES_DIR / 'test'


def tokenize(text):
    return re.findall(r'https?://\S+|www\.\S+|\w+|[^\w\s]', text.lower())


class BiLSTMAttention(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, num_classes, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids, lengths):
        outputs, _ = self.lstm(self.embedding(input_ids))
        scores = self.attention(outputs).squeeze(-1)
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        mask = positions < lengths.unsqueeze(1).to(input_ids.device)
        weights = torch.softmax(scores.masked_fill(~mask, -1e9), dim=1)
        context = (outputs * weights.unsqueeze(-1)).sum(dim=1)
        return self.fc(self.dropout(context))


def align_probabilities(probabilities, saved_labels):
    saved_labels = list(saved_labels)
    if len(saved_labels) != len(LABELS) or set(saved_labels) != set(LABELS):
        raise ValueError(f'Unexpected model labels: {saved_labels}')
    return probabilities[:, [saved_labels.index(label) for label in LABELS]]


def predict_logreg(model_path, texts):
    # Load only trusted joblib files.
    model = joblib.load(model_path)
    return align_probabilities(model.predict_proba(texts), model.classes_)


def predict_bilstm(checkpoint_path, texts, return_probabilities=False):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    vocab = checkpoint['vocab']
    saved_labels = checkpoint['labels']
    model = BiLSTMAttention(
        len(vocab), checkpoint['embedding_dim'], checkpoint['hidden_dim'],
        checkpoint['num_layers'], len(saved_labels), checkpoint['dropout']
    )
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(DEVICE).eval()
    max_length = checkpoint['max_length']
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            encoded, lengths = [], []
            for text in texts[start:start + BATCH_SIZE]:
                ids = [vocab.get(token, vocab['<UNK>']) for token in tokenize(text)[:max_length]]
                ids = ids or [vocab['<UNK>']]
                lengths.append(len(ids))
                encoded.append(ids + [vocab['<PAD>']] * (max_length - len(ids)))
            ids = torch.tensor(encoded, dtype=torch.long, device=DEVICE)
            lengths = torch.tensor(lengths, dtype=torch.long, device=DEVICE)
            probabilities.append(model(ids, lengths).softmax(dim=1).cpu().numpy())
    probs = align_probabilities(np.concatenate(probabilities), saved_labels)
    return probs if return_probabilities else np.asarray(LABELS)[probs.argmax(axis=1)]


def predict_bert(model_path, texts, return_probabilities=False):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True
    ).to(DEVICE).eval()
    saved_labels = [str(model.config.id2label[i]).lower() for i in range(model.config.num_labels)]
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            inputs = tokenizer(texts[start:start + BATCH_SIZE], padding=True,
                               truncation=True, max_length=128, return_tensors='pt')
            inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
            probabilities.append(model(**inputs).logits.softmax(dim=-1).cpu().numpy())
    probs = align_probabilities(np.concatenate(probabilities), saved_labels)
    return probs if return_probabilities else np.asarray(LABELS)[probs.argmax(axis=1)]


def evaluate(name, slug, probabilities, truth):
    if probabilities.shape != (len(truth), len(LABELS)):
        raise ValueError(f'Invalid probability shape for {name}')
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError(f'Invalid probabilities for {name}')
    predictions = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    suspicious = truth != 'ham'
    false_safe = int((suspicious & (predictions == 'ham')).sum())
    metrics = {
        'model': name, 'accuracy': accuracy_score(truth, predictions),
        'macro_f1': f1_score(truth, predictions, labels=LABELS, average='macro', zero_division=0),
        'weighted_f1': f1_score(truth, predictions, labels=LABELS, average='weighted', zero_division=0),
        'false_safe_count': false_safe,
        'false_safe_rate': false_safe / suspicious.sum() if suspicious.any() else np.nan,
        'false_alarm_count': int(((truth == 'ham') & (predictions != 'ham')).sum())
    }
    metrics_dir = METRICS_DIR / slug
    figures_dir = FIGURES_DIR / slug
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(truth, predictions, labels=LABELS, output_dict=True, zero_division=0)
    class_metrics = pd.DataFrame(report).T.loc[LABELS].copy()
    class_metrics['support'] = class_metrics['support'].astype(int)
    class_metrics.index.name = 'label'
    cm = pd.DataFrame(confusion_matrix(truth, predictions, labels=LABELS), index=LABELS, columns=LABELS)
    cm.index.name = 'actual'
    cm.columns.name = 'predicted'
    pd.DataFrame([metrics]).to_csv(metrics_dir / 'test_metrics.csv', index=False)
    class_metrics.to_csv(metrics_dir / 'class_metrics.csv')
    cm.to_csv(metrics_dir / 'confusion_matrix.csv')
    # Row IDs refer to the original, unchanged test CSV; avoid duplicating raw SMS text.
    rows = pd.DataFrame({'sample_id': np.arange(len(truth)), 'true_label': truth,
                         'predicted_label': predictions, 'correct': truth == predictions,
                         'confidence': probabilities.max(axis=1)})
    for i, label in enumerate(LABELS):
        rows[f'prob_{label}'] = probabilities[:, i]
    rows.to_csv(metrics_dir / 'predictions.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set(title=f'{name} — Test confusion matrix', xlabel='Predicted', ylabel='Actual')
    fig.tight_layout()
    fig.savefig(figures_dir / 'confusion_matrix.png', dpi=config.FIGURE_DPI)
    plt.close(fig)
    ax = class_metrics[['precision', 'recall', 'f1-score']].plot.bar(figsize=(8, 5), rot=0)
    ax.set(title=f'{name} — Test class metrics', ylabel='Score', ylim=(0, 1.05))
    ax.figure.tight_layout()
    ax.figure.savefig(figures_dir / 'class_metrics.png', dpi=config.FIGURE_DPI)
    plt.close(ax.figure)
    print(f'\n{name}\n{class_metrics.round(4)}\n{cm}')
    return metrics


def main():
    test = pd.read_csv(config.TEST_PATH)
    if not {'text', 'label'}.issubset(test.columns) or test.empty:
        raise ValueError('Test CSV must contain text and label columns and at least one row.')
    if not test['label'].isin(LABELS).all():
        raise ValueError('Unexpected test labels.')
    texts = test['text'].fillna('').astype(str).tolist()
    truth = test['label'].to_numpy()
    for path in (config.LOGREG_PATH, config.BILSTM_PATH, config.GLOVE_BILSTM_PATH, config.BERT_PATH):
        if not path.exists():
            raise FileNotFoundError(path)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Device: {DEVICE}; Test samples: {len(test):,}')
    results = []
    results.append(evaluate('TF-IDF + Logistic Regression', 'logreg', predict_logreg(config.LOGREG_PATH, texts), truth))
    for name, slug, path in [
        ('BiLSTM + Attention', 'bilstm', config.BILSTM_PATH),
        ('BiLSTM + GloVe + Attention', 'bilstm_glove', config.GLOVE_BILSTM_PATH)
    ]:
        results.append(evaluate(name, slug, predict_bilstm(path, texts, True), truth))
    results.append(evaluate('BERT', 'bert', predict_bert(config.BERT_PATH, texts, True), truth))
    summary = pd.DataFrame(results).sort_values('macro_f1', ascending=False)
    summary.to_csv(METRICS_DIR / 'all_models_comparison.csv', index=False)
    print('\nFinal test comparison:')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'\nMetrics: {METRICS_DIR}\nFigures: {FIGURES_DIR}')


if __name__ == '__main__':
    main()
