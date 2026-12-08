import argparse
import inspect
import shutil

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, EarlyStoppingCallback, set_seed)

if __package__:
    from . import config
else:
    import config

LABELS = config.LABELS
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = dict(enumerate(LABELS))
LABEL_IDS = list(ID_TO_LABEL)
MODEL_NAME = 'bert-base-uncased'
MAX_LENGTH = 128
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
EPOCHS = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
PATIENCE = 2
METRICS_DIR = config.METRICS_DIR / 'bert'
FIGURES_DIR = config.FIGURES_DIR / 'bert'


class SMSDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe, tokenizer):
        self.encodings = tokenizer(dataframe['text'].tolist(), truncation=True,
                                   padding='max_length', max_length=MAX_LENGTH)
        self.labels = dataframe['label'].map(LABEL_TO_ID).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(values[idx], dtype=torch.long)
                for key, values in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs['labels']
        outputs = model(**{key: value for key, value in inputs.items() if key != 'labels'})
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(prediction):
    logits, labels = prediction
    predicted = np.argmax(logits, axis=1)
    return {'accuracy': accuracy_score(labels, predicted),
            'macro_f1': f1_score(labels, predicted, labels=LABEL_IDS, average='macro', zero_division=0),
            'weighted_f1': f1_score(labels, predicted, labels=LABEL_IDS, average='weighted', zero_division=0)}


def load_data(path):
    df = pd.read_csv(path)
    df['text'] = df['text'].fillna('').astype(str)
    if not df['label'].isin(LABELS).all():
        raise ValueError(f'Unexpected labels in {path}')
    return df


def make_trainer(model, tokenizer, train, val, weights, train_mode):
    kwargs = dict(output_dir=str(config.BERT_DIR / 'checkpoints'),
                  num_train_epochs=EPOCHS, per_device_train_batch_size=TRAIN_BATCH_SIZE,
                  per_device_eval_batch_size=EVAL_BATCH_SIZE, learning_rate=LEARNING_RATE,
                  weight_decay=WEIGHT_DECAY, logging_strategy='steps', logging_steps=100,
                  save_strategy='epoch' if train_mode else 'no',
                  load_best_model_at_end=train_mode, metric_for_best_model='macro_f1',
                  greater_is_better=True, save_total_limit=2, seed=config.SEED,
                  data_seed=config.SEED, fp16=torch.cuda.is_available(), report_to='none')
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    key = 'eval_strategy' if 'eval_strategy' in parameters else 'evaluation_strategy'
    kwargs[key] = 'epoch' if train_mode else 'no'
    tokenizer_key = ('processing_class' if 'processing_class' in
                     inspect.signature(Trainer.__init__).parameters else 'tokenizer')
    return WeightedTrainer(model=model, args=TrainingArguments(**kwargs),
                           train_dataset=train, eval_dataset=val, compute_metrics=compute_metrics,
                           class_weights=weights,
                           callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE)] if train_mode else [],
                           **{tokenizer_key: tokenizer})


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=config.FIGURE_DPI, bbox_inches='tight')
    plt.close()


def plot_history(history):
    if history.empty or 'epoch' not in history:
        return
    for column, title, filename in [('eval_macro_f1', 'Validation Macro-F1', 'f1_curves.png'),
                                    ('eval_accuracy', 'Validation accuracy', 'accuracy_curves.png')]:
        if column in history and history[column].notna().any():
            rows = history.dropna(subset=[column, 'epoch'])
            plt.figure(figsize=(8, 5))
            plt.plot(rows['epoch'], rows[column], marker='o')
            plt.xlabel('Epoch')
            plt.ylabel(title)
            plt.title('BERT - ' + title)
            save_figure(filename)
    plt.figure(figsize=(8, 5))
    plotted = False
    for column, label in [('loss', 'Training (logged steps)'), ('eval_loss', 'Validation')]:
        if column in history and history[column].notna().any():
            rows = history.dropna(subset=[column, 'epoch'])
            plt.plot(rows['epoch'], rows[column], label=label)
            plotted = True
    if plotted:
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('BERT - Loss')
        plt.legend()
        save_figure('loss_curves.png')
    else:
        plt.close()


def save_results(output, history):
    y_true = output.label_ids
    y_pred = np.argmax(output.predictions, axis=1)
    scores = compute_metrics((output.predictions, y_true))
    metrics = pd.DataFrame([{'model': 'BERT', **scores,
                             'validation_loss': output.metrics.get('test_loss')}])
    metrics.to_csv(METRICS_DIR / 'validation_metrics.csv', index=False)
    report = classification_report(y_true, y_pred, labels=LABEL_IDS, target_names=LABELS,
                                   output_dict=True, zero_division=0)
    classes = pd.DataFrame(report).T.loc[LABELS].copy()
    classes.index.name = 'label'
    classes['support'] = classes['support'].astype(int)
    classes.to_csv(METRICS_DIR / 'class_metrics.csv')
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=LABEL_IDS), index=LABELS, columns=LABELS)
    cm.index.name = 'actual'
    cm.columns.name = 'predicted'
    cm.to_csv(METRICS_DIR / 'confusion_matrix.csv')
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('BERT - Validation confusion matrix')
    plt.xlabel('Predicted label')
    plt.ylabel('Actual label')
    save_figure('confusion_matrix.png')
    classes[['precision', 'recall', 'f1-score']].plot(kind='bar', figsize=(9, 5), rot=0)
    plt.title('BERT - Class-level performance')
    plt.ylim(0, 1.05)
    save_figure('class_metrics.png')
    if not history.empty:
        history.to_csv(METRICS_DIR / 'training_history.csv', index=False)
        plot_history(history)
    print(metrics.to_string(index=False))
    print(classes.round(4))
    print(cm)
    for name in ['logreg', 'bilstm', 'bilstm_glove']:
        path = config.METRICS_DIR / name / 'validation_metrics.csv'
        if path.exists():
            baseline = pd.read_csv(path)['macro_f1'].iloc[0]
            print(f'Macro-F1 difference from {name}: {scores["macro_f1"] - baseline:+.4f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true', help='Fine-tune a new BERT model')
    options = parser.parse_args()
    set_seed(config.SEED)
    old_dir = config.BASE_DIR / 'models' / 'sms_bert_v1'
    if options.train and (config.BERT_PATH.exists() or (config.BERT_DIR / 'checkpoints').exists()):
        raise FileExistsError('Back up the existing BERT model and checkpoints before retraining.')
    for folder in [METRICS_DIR, FIGURES_DIR, config.BERT_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
    train_df = load_data(config.TRAIN_PATH)
    val_df = load_data(config.VAL_PATH)
    counts = train_df['label'].value_counts().reindex(LABELS, fill_value=0)
    if (counts == 0).any():
        raise ValueError('Training data must contain all classes.')
    weights = torch.tensor(np.sqrt(len(train_df) / (len(LABELS) * counts.values)), dtype=torch.float32)
    print(f'Device: {"cuda" if torch.cuda.is_available() else "cpu"}')
    print(f'Training samples: {len(train_df):,}\nValidation samples: {len(val_df):,}')
    if options.train:
        source = MODEL_NAME
    else:
        if not config.BERT_PATH.exists():
            old_model = old_dir / 'best_model'
            if not old_model.is_dir():
                raise FileNotFoundError(f'No saved BERT model at {config.BERT_PATH} or {old_model}')
            shutil.copytree(old_model, config.BERT_PATH)
        source = str(config.BERT_PATH)
    tokenizer = AutoTokenizer.from_pretrained(source)
    if options.train:
        model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=len(LABELS), id2label=ID_TO_LABEL, label2id=LABEL_TO_ID)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(source)
        if model.config.id2label != ID_TO_LABEL:
            raise ValueError('Saved BERT label mapping differs from config.LABELS.')
    train = SMSDataset(train_df, tokenizer) if options.train else None
    val = SMSDataset(val_df, tokenizer)
    trainer = make_trainer(model, tokenizer, train, val, weights, options.train)
    if options.train:
        trainer.train()
        # Reload the selected checkpoint explicitly rather than relying on in-place restoration.
        best = trainer.state.best_model_checkpoint
        if not best:
            raise RuntimeError('No best checkpoint was selected.')
        history = pd.DataFrame(trainer.state.log_history)
        history.to_csv(METRICS_DIR / 'training_history.csv', index=False)
        model = AutoModelForSequenceClassification.from_pretrained(best)
        model.save_pretrained(config.BERT_PATH)
        tokenizer.save_pretrained(config.BERT_PATH)
        trainer = make_trainer(model, tokenizer, None, val, weights, False)
    else:
        history = pd.DataFrame()
        for path in [METRICS_DIR / 'training_history.csv', old_dir / 'training_history.csv']:
            if path.is_file():
                history = pd.read_csv(path)
                break
    sns.set_theme(style='whitegrid')
    save_results(trainer.predict(val), history)
    print(f'Model: {config.BERT_PATH}\nMetrics: {METRICS_DIR}\nFigures: {FIGURES_DIR}')


if __name__ == '__main__':
    main()
