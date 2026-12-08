"""FinBuddy: train on clean + noisy SMS; paired robustness evaluation.
Run beside 09_robustness_testing.py and 06_evaluate_all_models.py.
"""
import argparse
import importlib
import inspect
import json
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, recall_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback

DATA = config.PROCESSED_DIR
LABELS = config.LABELS
SEED = config.SEED
rob = importlib.import_module('09_robustness_testing')


def load(split):
    df = pd.read_csv(DATA / f'sms_{split}.csv')
    df['text'] = df.text.fillna('').astype(str)
    if set(df.label) != set(LABELS):
        raise ValueError(f'Unexpected labels in {split}')
    return df


def augment(train, forbidden, fraction):
    rng = random.Random('42-train-augmentation')
    used = set(train.text) | forbidden
    rows = []
    stats = []
    for label, group in train.groupby('label'):
        picked = group.sample(frac=fraction, random_state=SEED)
        accepted = 0
        for _, row in picked.iterrows():
            kind = rng.choice(['typos_10', 'typos_20', 'leetspeak', 'both'])
            text = row.text
            for scenario in (['typos_20', 'leetspeak'] if kind == 'both' else [kind]):
                text = rob.perturb(text, scenario, rng.randrange(2**63))
            if text in used:
                continue
            used.add(text)
            rows.append({'text': text, 'label': label})
            accepted += 1
        stats.append(dict(label=label, original=len(group), selected=len(picked), accepted=accepted, rejected=len(picked)-accepted))
    combined = pd.concat([train[['text','label']], pd.DataFrame(rows, columns=['text','label'])], ignore_index=True)
    return combined, pd.DataFrame(stats)


class SMSDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer):
        self.encodings = tokenizer(df.text.tolist(), truncation=True, padding='max_length', max_length=128)
        self.labels = [LABELS.index(x) for x in df.label]
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i], dtype=torch.long) for k,v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[i], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**{k:v for k,v in inputs.items() if k != 'labels'})
        loss = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(outputs.logits.device))(outputs.logits, inputs['labels'])
        return (loss, outputs) if return_outputs else loss


def metrics(p):
    logits, y = p
    pred = logits.argmax(axis=1)
    return dict(accuracy=accuracy_score(y,pred), macro_f1=f1_score(y,pred,labels=list(range(4)),average='macro',zero_division=0), weighted_f1=f1_score(y,pred,labels=list(range(4)),average='weighted',zero_division=0))


def train_bert(train, val, out, epochs, metrics_dir):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    tok = AutoTokenizer.from_pretrained('bert-base-uncased')
    model = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased',num_labels=4,id2label=dict(enumerate(LABELS)),label2id={l:i for i,l in enumerate(LABELS)})
    counts = train.label.value_counts().reindex(LABELS).values
    weights = torch.tensor(np.sqrt(len(train)/(4*counts)),dtype=torch.float32)
    kw = dict(output_dir=str(out/'checkpoints'),num_train_epochs=epochs,per_device_train_batch_size=8,per_device_eval_batch_size=16,learning_rate=2e-5,weight_decay=.01,logging_strategy='steps',logging_steps=100,save_strategy='epoch',load_best_model_at_end=True,metric_for_best_model='macro_f1',greater_is_better=True,save_total_limit=2,seed=SEED,data_seed=SEED,fp16=torch.cuda.is_available(),report_to='none')
    kw['eval_strategy' if 'eval_strategy' in inspect.signature(TrainingArguments.__init__).parameters else 'evaluation_strategy']='epoch'
    tk = 'processing_class' if 'processing_class' in inspect.signature(Trainer.__init__).parameters else 'tokenizer'
    trainer = WeightedTrainer(model=model,args=TrainingArguments(**kw),train_dataset=SMSDataset(train,tok),eval_dataset=SMSDataset(val,tok),compute_metrics=metrics,callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],class_weights=weights,**{tk:tok})
    trainer.train()
    best = trainer.state.best_model_checkpoint
    if not best:
        raise RuntimeError('No best checkpoint selected')
    best_model = AutoModelForSequenceClassification.from_pretrained(best)
    best_model.save_pretrained(out / 'best_model')
    tok.save_pretrained(out / 'best_model')
    del best_model
    pd.DataFrame(trainer.state.log_history).to_csv(metrics_dir/'training_history.csv',index=False)
    del trainer, model
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def evaluate(df, out, figures, model_dir):
    ev = importlib.import_module('06_evaluate_all_models')
    if ev.LABELS != LABELS or rob.LABELS != LABELS: raise ValueError('Label order mismatch')
    models = {'Original LR':joblib.load(config.LOGREG_PATH).predict,'Augmented LR':joblib.load(model_dir/'sms_tfidf_logreg_augmented.joblib').predict,'Original BERT':lambda x:ev.predict_bert(config.BERT_PATH,x),'Augmented BERT':lambda x:ev.predict_bert(model_dir/'best_model',x)}
    texts = df.text.tolist(); y = df.label.to_numpy(); suspicious = y!='ham'
    rows=[]; classes=[]; clean={}
    for scenario in rob.SCENARIOS:
        noisy=[rob.perturb(t,scenario,SEED+i*1009) for i,t in enumerate(texts)]
        changed=np.array([a!=b for a,b in zip(texts,noisy)])
        for name,predict in models.items():
            pred=np.asarray(predict(noisy))
            if len(pred)!=len(y) or not set(pred).issubset(LABELS): raise ValueError('Invalid predictions')
            if scenario=='clean':
                clean[name]=pred.copy()
                slug=name.lower().replace(' ','_')
                (out/f'{slug}_report.txt').write_text(classification_report(y,pred,labels=LABELS,zero_division=0),encoding='utf-8')
                pd.DataFrame(confusion_matrix(y,pred,labels=LABELS),index=LABELS,columns=LABELS).to_csv(out/f'{slug}_confusion_matrix.csv')
            row=dict(model=name,scenario=scenario,noise_family='clean' if scenario=='clean' else 'seen' if scenario in ['typos_10','typos_20','leetspeak'] else 'partly seen' if scenario=='combined' else 'unseen',n=len(y),changed_count=int(changed.sum()),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=LABELS,average='macro',zero_division=0),weighted_f1=f1_score(y,pred,labels=LABELS,average='weighted',zero_division=0),false_safe_rate=float(np.mean(pred[suspicious]=='ham')),prediction_flip_rate=float(np.mean(pred!=clean[name])),changed_subset_accuracy=float(np.mean(pred[changed]==y[changed])) if changed.any() else np.nan)
            rows.append(row)
            for label,f1,recall in zip(LABELS,f1_score(y,pred,labels=LABELS,average=None,zero_division=0),recall_score(y,pred,labels=LABELS,average=None,zero_division=0)):
                classes.append(dict(model=name,scenario=scenario,label=label,f1=f1,recall=recall))
            print(name,scenario,f"Macro-F1={row['macro_f1']:.4f}",flush=True)
    results=pd.DataFrame(rows)
    results['macro_f1_drop']=results.model.map(results[results.scenario=='clean'].set_index('model').macro_f1)-results.macro_f1
    results.to_csv(out/'robustness_comparison.csv',index=False)
    pd.DataFrame(classes).to_csv(out/'class_level_robustness.csv',index=False)
    for metric in ['macro_f1','macro_f1_drop','false_safe_rate']:
        ax=results.pivot(index='scenario',columns='model',values=metric).reindex(rob.SCENARIOS).plot.bar(figsize=(11,5),rot=25)
        ax.set_ylabel(metric); ax.figure.tight_layout()
        ax.figure.savefig(figures / f'{metric}.png', dpi=config.FIGURE_DPI)
        plt.close(ax.figure)
    print(results.pivot(index='scenario',columns='model',values='macro_f1').round(4))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--frac',type=float,default=1.)
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--aug-frac',type=float,default=.5)
    p.add_argument('--eval-only',action='store_true')
    p.add_argument('--final',action='store_true')
    a=p.parse_args()
    if not 0<a.frac<=1 or not 0<a.aug_frac<=1 or a.epochs<1: p.error('Invalid fraction or epochs')
    smoke=a.frac<1
    if smoke and a.final: p.error('Final evaluation requires full data')
    model_dir = config.MODEL_DIR / 'sms_bert_augmented_smoke' if smoke else config.AUGMENTED_BERT_DIR
    experiment = 'noise_augmentation_smoke' if smoke else 'noise_augmentation'
    split = 'test' if a.final else 'validation'
    out = config.METRICS_DIR / experiment / split
    figures = config.FIGURES_DIR / experiment / split
    figures.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    val=load('validation')
    if not (a.eval_only or a.final):
        if (model_dir/'best_model').exists() or (model_dir/'checkpoints').exists(): p.error('Checkpoint already exists; use --eval-only or archive it before retraining')
        model_dir.mkdir(parents=True,exist_ok=True)
        train=load('train')
        # Do not consult test data during training preparation.
        forbidden = set(val.text)
        if smoke:
            train=train.groupby('label',group_keys=False).sample(frac=a.frac,random_state=SEED)
        aug,stats=augment(train,forbidden,a.aug_frac)
        print(stats.to_string(index=False)); print(f'Train: {len(train)} -> {len(aug)}')
        stats.to_csv(out/'augmentation_counts.csv',index=False)
        (out/'augmentation_config.json').write_text(json.dumps(dict(seed=SEED,augmentation_fraction=a.aug_frac,training_fraction=a.frac,epochs=a.epochs,training_noise=['typos_10','typos_20','leetspeak','both'],actual_rows=len(aug)),indent=2))
        lr=clone(joblib.load(config.LOGREG_PATH))
        lr.fit(aug.text,aug.label); joblib.dump(lr,model_dir/'sms_tfidf_logreg_augmented.joblib')
        train_bert(aug, val, model_dir, a.epochs, out)
    evaluate(load('test') if a.final else val, out, figures, model_dir)
    print('Saved:',out)

if __name__=='__main__':
    main()
