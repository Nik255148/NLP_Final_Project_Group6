"""FinBuddy SMS inference API for the app and explainability scripts."""
import argparse
import importlib
import json
from functools import lru_cache

import numpy as np

if __package__:
    from . import config
else:
    import config

LABELS = tuple(config.LABELS)
MODELS = ('logreg', 'bilstm', 'glove', 'bert')
BATCH_SIZE = 64


@lru_cache(maxsize=4)
def load_model(name):
    if name not in MODELS:
        raise ValueError(f'Unknown model: {name}')
    if name == 'logreg':
        import joblib
        model = joblib.load(config.LOGREG_PATH)
        return model, list(model.classes_), None

    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'bert':
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tokenizer = AutoTokenizer.from_pretrained(config.BERT_PATH, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            config.BERT_PATH, local_files_only=True).to(device).eval()
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        return model, labels, (tokenizer, device)

    module = f'{__package__}.06_evaluate_all_models' if __package__ else '06_evaluate_all_models'
    evaluation = importlib.import_module(module)
    path = config.BILSTM_PATH if name == 'bilstm' else config.GLOVE_BILSTM_PATH
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    vocab = checkpoint['vocab']
    labels = checkpoint['labels']
    model = evaluation.BiLSTMAttention(
        len(vocab), checkpoint['embedding_dim'], checkpoint['hidden_dim'],
        checkpoint['num_layers'], len(labels), checkpoint['dropout'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.to(device).eval(), labels, (vocab, checkpoint['max_length'], evaluation.tokenize, device)


def predict_proba(texts, model_name='bert'):
    """Return an (n_messages, 4) array in LABELS order. Empty strings are allowed for explainers."""
    texts = [texts] if isinstance(texts, str) else list(texts)
    if any(not isinstance(text, str) for text in texts):
        raise ValueError('All messages must be strings.')
    model, labels, extra = load_model(model_name)
    labels = [str(label).lower() for label in labels]
    if len(labels) != len(LABELS) or set(labels) != set(LABELS):
        raise ValueError(f'Unexpected model labels: {labels}')
    if not texts:
        return np.empty((0, len(LABELS)))
    if model_name == 'logreg':
        scores = model.predict_proba(texts)
    else:
        import torch
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), BATCH_SIZE):
                batch = texts[start:start + BATCH_SIZE]
                if model_name == 'bert':
                    tokenizer, device = extra
                    inputs = tokenizer(batch, padding=True, truncation=True,
                                       max_length=128, return_tensors='pt')
                    logits = model(**{k: v.to(device) for k, v in inputs.items()}).logits
                else:
                    vocab, max_length, tokenize, device = extra
                    encoded, lengths = [], []
                    for text in batch:
                        ids = [vocab.get(t, vocab['<UNK>']) for t in tokenize(text)[:max_length]]
                        ids = ids or [vocab['<UNK>']]
                        lengths.append(len(ids))
                        encoded.append(ids + [vocab['<PAD>']] * (max_length - len(ids)))
                    inputs = torch.tensor(encoded, dtype=torch.long, device=device)
                    lengths = torch.tensor(lengths, dtype=torch.long, device=device)
                    logits = model(inputs, lengths)
                batches.append(logits.float().softmax(dim=-1).cpu().numpy())
        scores = np.concatenate(batches)
    scores = scores[:, [labels.index(label) for label in LABELS]]
    if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Invalid model probabilities.')
    return scores


def predict(text, model_name='bert'):
    """Return a JSON-compatible prediction with uncalibrated confidence."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Enter a non-empty SMS message.')
    scores = predict_proba([text], model_name)[0]
    index = int(scores.argmax())
    return {'model': model_name, 'label': LABELS[index],
            'confidence': float(scores[index]),
            'probabilities': dict(zip(LABELS, map(float, scores)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text', required=True)
    parser.add_argument('--model', choices=(*MODELS, 'all'), default='bert')
    args = parser.parse_args()
    names = MODELS if args.model == 'all' else (args.model,)
    results = [predict(args.text, name) for name in names]
    print(json.dumps(results if args.model == 'all' else results[0], indent=2))


if __name__ == '__main__':
    main()
