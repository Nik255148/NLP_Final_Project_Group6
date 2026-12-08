"""FinBuddy email model: fine-tuned transformer (DistilBERT by default), 4 classes.

Input:  Code/data/processed/email_{train,validation,test}.csv
Output: Code/models/email_bert/                     (model + tokenizer + finbuddy_config.json,
                                                    used by SHAP and the Streamlit app)
        Code/results/metrics/email_bert_*           (metrics, predictions, accuracy by source)
        Code/results/figures/email_bert_*           (confusion matrices)

Same protocol as 02_email_tfidf_lr.py:
  - results on the VALIDATION set by default; TEST only with --final (once, at the end)
  - shared evaluate() from eval_utils.py
  - cross-source test: train on TREC_05 only -> evaluate on SpamAssassin (ham/spam)

Steps
  1. Tokenize with head+tail truncation (first ~3/4 + last ~1/4 of the token budget),
     so the end of long emails (links, sign-offs, "reply with your bank details") is kept.
  2. Fine-tune with a class-weighted cross-entropy loss (phishing + financial_scam ~7%).
     Best epoch chosen by validation macro-F1.
  3. Evaluate, save predictions (+ class probabilities) and accuracy by source.
  4. Cross-source run (separate model, trained on TREC_05 only; best epoch picked on
     TREC_05 validation so SpamAssassin stays unseen).

Run (6 GB GPU defaults):
  python Code/src/models/03_email_bert.py --frac 0.1 --epochs 1   # smoke test
  python Code/src/models/03_email_bert.py                         # full run
  python Code/src/models/03_email_bert.py --model bert-base-uncased --batch 4 --grad-accum 8
  python Code/src/models/03_email_bert.py --final                 # test set, once
If CUDA runs out of memory: --batch 4 --grad-accum 8
"""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import shutil
import time

os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)
from sklearn.metrics import f1_score

CODE_DIR = next(p for p in Path(__file__).resolve().parents if p.name == 'Code')  # works at any folder depth
SPLIT_DIR = CODE_DIR / 'data' / 'processed'
MODEL_DIR = CODE_DIR / 'models'
RESULTS = CODE_DIR / 'results'
# Trainer checkpoints go to a local folder (not the synced Google Drive project folder)
CKPT_DIR = Path.home() / '.finbuddy_checkpoints'
LABELS = ['ham', 'spam', 'phishing', 'financial_scam']
SEED = 42
HEAD_FRAC = 0.75     # share of the token budget taken from the start of the email
CHAR_CAP = 20_000    # pre-trim huge emails (max is ~90k words) before tokenizing

# load evaluate() from eval_utils.py (module name can't start with a digit)
_spec = importlib.util.spec_from_file_location(
    'eval_utils', Path(__file__).resolve().parent / 'eval_utils.py')
_eval_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval_utils)
evaluate = _eval_utils.evaluate


def load(name):
    return pd.read_csv(SPLIT_DIR / f'email_{name}.csv', encoding='utf-8-sig',
                       keep_default_na=False)


def head_tail_encode(texts, tokenizer, max_len):
    """Tokenize; if too long keep the first HEAD_FRAC and last part of the tokens."""
    # [CLS] ... [SEP] for BERT-family, <s> ... </s> for RoBERTa-family
    start = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    end = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    budget = max_len - 2
    n_head = int(budget * HEAD_FRAC)
    n_tail = budget - n_head
    trimmed = [t if len(t) <= CHAR_CAP else t[:CHAR_CAP * 3 // 4] + ' ' + t[-CHAR_CAP // 4:]
               for t in texts]
    ids = tokenizer(trimmed, add_special_tokens=False, truncation=False)['input_ids']
    out = []
    for seq in ids:
        if len(seq) > budget:
            seq = seq[:n_head] + seq[-n_tail:]
        out.append([start] + seq + [end])
    return out


class EmailDataset(torch.utils.data.Dataset):
    def __init__(self, input_ids, labels=None):
        self.input_ids, self.labels = input_ids, labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i):
        item = {'input_ids': self.input_ids[i], 'attention_mask': [1] * len(self.input_ids[i])}
        if self.labels is not None:
            item['labels'] = int(self.labels[i])
        return item


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy (handles the ~7% minority classes)."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        w = self.class_weights.to(outputs.logits.device, dtype=outputs.logits.dtype)
        loss = nn.functional.cross_entropy(outputs.logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


def balanced_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    return torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float)


def train_model(train_df, val_df, labels, args, run_name):
    """Fine-tune on train_df, pick best epoch on val_df (macro-F1). Returns (trainer, tok)."""
    set_seed(SEED)
    lab2id = {l: i for i, l in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(args.model)
    t = time.time()
    tr_ids = head_tail_encode(train_df['text'].tolist(), tok, args.max_len)
    va_ids = head_tail_encode(val_df['text'].tolist(), tok, args.max_len)
    y_tr = train_df['label'].map(lab2id).to_numpy()
    y_va = val_df['label'].map(lab2id).to_numpy()
    print(f'[{run_name}] tokenized {len(tr_ids):,} train / {len(va_ids):,} val '
          f'in {time.time() - t:.0f}s')

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels),
        id2label={i: l for l, i in lab2id.items()}, label2id=lab2id)

    def metrics(p):
        pred = p.predictions.argmax(-1)
        return {'macro_f1': f1_score(p.label_ids, pred, average='macro'),
                'accuracy': float((pred == p.label_ids).mean())}

    targs = TrainingArguments(
        output_dir=str(CKPT_DIR / run_name),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=0.06,             # float < 1 = ratio of total steps (transformers 5)
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 4,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.grad_ckpt,
        fp16=torch.cuda.is_available(),
        eval_strategy='epoch',
        save_strategy='epoch',
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model='macro_f1',
        greater_is_better=True,
        logging_steps=100,
        dataloader_num_workers=0,
        report_to='none',
        seed=SEED,
    )
    trainer = WeightedTrainer(
        model=model, args=targs,
        train_dataset=EmailDataset(tr_ids, y_tr), eval_dataset=EmailDataset(va_ids, y_va),
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metrics,
        class_weights=balanced_weights(y_tr, len(labels)),
    )
    t = time.time()
    trainer.train()
    print(f'[{run_name}] training took {(time.time() - t) / 60:.1f} min')
    log = pd.DataFrame([r for r in trainer.state.log_history if 'eval_macro_f1' in r])
    if len(log):
        print(log[['epoch', 'eval_loss', 'eval_macro_f1', 'eval_accuracy']].round(4)
              .to_string(index=False))
    return trainer, tok, log


def predict_proba(trainer, tok, texts, max_len):
    ids = head_tail_encode(list(texts), tok, max_len)
    logits = trainer.predict(EmailDataset(ids)).predictions
    return torch.softmax(torch.tensor(logits, dtype=torch.float), dim=-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true',
                    help='evaluate on the held-out TEST set (only once, at the end)')
    ap.add_argument('--model', default='distilbert-base-uncased')
    ap.add_argument('--frac', type=float, default=1.0,
                    help='stratified fraction of train/val to use (e.g. 0.1 smoke test)')
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--max-len', type=int, default=256)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--no-grad-ckpt', dest='grad_ckpt', action='store_false',
                    help='disable gradient checkpointing (faster, more VRAM)')
    ap.add_argument('--skip-cross-source', action='store_true')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | CUDA: {torch.cuda.is_available()}'
          + (f' ({torch.cuda.get_device_name(0)})' if torch.cuda.is_available() else ''))
    train, val, test = load('train'), load('validation'), load('test')
    smoke = args.frac < 1.0
    if smoke:
        sample = lambda d: (d.groupby('label', group_keys=False)
                            .sample(frac=args.frac, random_state=SEED))
        train, val = sample(train), sample(val)
    print(f'train {len(train):,} | validation {len(val):,} | test {len(test):,}')

    short = args.model.split('/')[-1].replace('-uncased', '').replace('-base', '')
    tag = 'email_bert' if short == 'distilbert' else f'email_{short}'
    tag += '_smoke' if smoke else ''

    # 1-2. Fine-tune (best epoch by validation macro-F1)
    trainer, tok, log = train_model(train, val, LABELS, args, tag)
    out_dir = MODEL_DIR / tag
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    with open(out_dir / 'finbuddy_config.json', 'w') as f:
        json.dump({'labels': LABELS, 'max_len': args.max_len, 'head_frac': HEAD_FRAC,
                   'char_cap': CHAR_CAP, 'base_model': args.model, 'epochs': args.epochs,
                   'lr': args.lr, 'train_rows': len(train)}, f, indent=2)
    print(f'Saved model: {out_dir}')
    (RESULTS / 'metrics').mkdir(parents=True, exist_ok=True)
    log.to_csv(RESULTS / 'metrics' / f'{tag}_epoch_log.csv', index=False)

    # 3. Evaluate on validation (or test with --final)
    split_name = 'test' if args.final else 'validation'
    ev = test if args.final else val
    name = tag + ('_TEST' if args.final else '_val')
    prob = predict_proba(trainer, tok, ev['text'], args.max_len)
    pred = np.array(LABELS)[prob.argmax(1)]
    evaluate(ev['label'].to_numpy(), pred, prob, LABELS, name, RESULTS,
             title=f'Email {short} ({split_name} set)')
    preds = pd.DataFrame({'text': ev['text'].str[:300].to_numpy(), 'true': ev['label'].to_numpy(),
                          'pred': pred, 'source_dataset': ev['source_dataset'].to_numpy()})
    for i, l in enumerate(LABELS):
        preds[f'p_{l}'] = prob[:, i].round(5)
    preds.to_csv(RESULTS / 'metrics' / f'{name}_predictions.csv', index=False)

    by_src = (pd.DataFrame({'src': ev['source_dataset'].to_numpy(),
                            'ok': pred == ev['label'].to_numpy()})
              .groupby('src')['ok'].agg(['mean', 'size'])
              .rename(columns={'mean': 'accuracy', 'size': 'n'}))
    by_src.to_csv(RESULTS / 'metrics' / f'{name}_accuracy_by_source.csv')
    print(f'\n{split_name} accuracy by source:\n' + by_src.round(4).to_string())

    del trainer
    torch.cuda.empty_cache()

    # 4. Cross-source generalisation for ham/spam: TREC_05 -> SpamAssassin
    if not args.skip_cross_source:
        cs_tr = train[train['source_dataset'] == 'TREC_05']
        cs_va = val[val['source_dataset'] == 'TREC_05']        # for best-epoch selection only
        cs_te = ev[ev['source_dataset'] == 'SpamAssassin']     # validation unless --final
        cs_trainer, cs_tok, _ = train_model(cs_tr, cs_va, ['ham', 'spam'], args,
                                            tag + '_cross_source')
        p2 = predict_proba(cs_trainer, cs_tok, cs_te['text'], args.max_len)
        evaluate(cs_te['label'].to_numpy(), np.array(['ham', 'spam'])[p2.argmax(1)], p2,
                 ['ham', 'spam'], name + '_cross_source', RESULTS,
                 title=f'{short}: train TREC_05 -> test SpamAssassin')
        del cs_trainer

    shutil.rmtree(CKPT_DIR, ignore_errors=True)   # local checkpoints no longer needed


if __name__ == '__main__':
    main()
