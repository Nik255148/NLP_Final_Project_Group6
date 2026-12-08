"""FinBuddy: paired SMS robustness evaluation, no training or data edits.
Run from Code/src/models. Default: final test split; --split validation for development.
Uses the inference functions from 06_evaluate_all_models.py.
"""
import argparse
import re
import random
import json
import importlib

if __package__:
    from . import config
else:
    import config

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, recall_score

LABELS = config.LABELS
SEED = config.SEED
URL = re.compile(r'https?://\S+|www\.\S+', re.I)
WORD = re.compile(r'\b[A-Za-z]{4,}\b')
SYN = {'urgent':'immediate','purchase':'buy','receive':'get','assist':'help',
       'contact':'reach','begin':'start','finish':'complete','reply':'respond'}
SCENARIOS = ['clean','typos_10','typos_20','leetspeak','synonyms','spacing','url_mask','combined']


def perturb(text, scenario, seed):
    rng = random.Random(seed)
    def words(s, fn, rate):
        # Preserve URLs during word-level changes.
        pieces = re.split('('+URL.pattern+')', s, flags=re.I)
        for i in range(0, len(pieces), 2):
            pieces[i] = WORD.sub(lambda m: fn(m.group()) if rng.random() < rate else m.group(), pieces[i])
        return ''.join(pieces)
    def typo(w):
        j = rng.randrange(1, len(w)-1)
        return w[:j]+w[j+1]+w[j]+w[j+2:]
    def leet(w):
        return w.translate(str.maketrans('aeiosAEIOS','4310543105'))
    if scenario == 'clean': return text
    if scenario in ('typos_10','typos_20'):
        return words(text, typo, .1 if scenario == 'typos_10' else .2)
    if scenario == 'leetspeak': return words(text, leet, .2)
    if scenario == 'spacing': return words(text, lambda w: ' '.join(w), .1)
    if scenario == 'synonyms': return words(text, lambda w: SYN.get(w.lower(),w), .5)
    if scenario == 'url_mask': return URL.sub('[URL]', text)
    if scenario == 'combined':
        for j, kind in enumerate(('typos_20','leetspeak','spacing','url_mask')):
            text = perturb(text, kind, seed+100+j)
        return text
    raise ValueError(scenario)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=['validation','test'], default='test')
    args = p.parse_args()
    source = config.TEST_PATH if args.split == 'test' else config.VAL_PATH
    out = config.METRICS_DIR / 'robustness' / args.split
    figures = config.FIGURES_DIR / 'robustness' / args.split
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(source)
    texts = df['text'].fillna('').astype(str).tolist()
    y = df['label'].to_numpy()
    if set(y) != set(LABELS):
        raise ValueError('Unexpected dataset labels')

    module = f'{__package__}.06_evaluate_all_models' if __package__ else '06_evaluate_all_models'
    evaluator = importlib.import_module(module)
    print('Device:', evaluator.DEVICE, flush=True)
    models = {
        'TF-IDF + Logistic Regression': lambda x: np.asarray(LABELS)[evaluator.predict_logreg(config.LOGREG_PATH, x).argmax(axis=1)],
        'BiLSTM + Attention': lambda x: evaluator.predict_bilstm(config.BILSTM_PATH, x),
        'BiLSTM + GloVe + Attention': lambda x: evaluator.predict_bilstm(config.GLOVE_BILSTM_PATH, x),
        'BERT': lambda x: evaluator.predict_bert(config.BERT_PATH, x),
    }
    rows, classes, clean_predictions = [], [], {}
    for scenario in SCENARIOS:
        noisy = [perturb(t,scenario,SEED+i*1009) for i,t in enumerate(texts)]
        changed = np.array([a!=b for a,b in zip(texts,noisy)])
        for name, predict in models.items():
            pred = np.asarray(predict(noisy))
            if len(pred) != len(y) or not set(pred).issubset(LABELS):
                raise ValueError(f'Invalid predictions from {name}')
            if scenario == 'clean': clean_predictions[name] = pred.copy()
            baseline = clean_predictions[name]
            suspicious = y!='ham'
            row = dict(model=name, scenario=scenario, n=len(y), changed_count=int(changed.sum()),
                       changed_fraction=float(changed.mean()), accuracy=accuracy_score(y,pred),
                       macro_f1=f1_score(y,pred,labels=LABELS,average='macro',zero_division=0),
                       weighted_f1=f1_score(y,pred,labels=LABELS,average='weighted',zero_division=0),
                       prediction_flip_rate=float(np.mean(pred!=baseline)),
                       false_safe_count=int(np.sum(pred[suspicious]=='ham')),
                       false_safe_rate=float(np.mean(pred[suspicious]=='ham')),
                       changed_subset_accuracy=float(np.mean(pred[changed]==y[changed])) if changed.any() else np.nan)
            rows.append(row)
            for label, f1, recall in zip(LABELS,f1_score(y,pred,labels=LABELS,average=None,zero_division=0),recall_score(y,pred,labels=LABELS,average=None,zero_division=0)):
                classes.append(dict(model=name,scenario=scenario,label=label,f1=f1,recall=recall))
            print(f'{name:30s} {scenario:12s} Macro-F1={row["macro_f1"]:.4f} changed={changed.sum()}',flush=True)
    results = pd.DataFrame(rows)
    clean = results[results.scenario=='clean'].set_index('model').macro_f1
    results['macro_f1_drop'] = results.model.map(clean)-results.macro_f1
    if args.split == 'test':
        reference = pd.read_csv(config.METRICS_DIR / 'test' / 'all_models_comparison.csv')
        expected = reference.set_index('model')['macro_f1']
        for name in models:
            if abs(clean[name] - expected[name]) > 0.0001:
                raise ValueError(f'{name}: clean score differs from script 06')
    results.to_csv(out / 'robustness_comparison.csv', index=False)
    pd.DataFrame(classes).to_csv(out / 'class_level_robustness.csv', index=False)
    for metric, title in [('macro_f1','Macro-F1 under noise'),('macro_f1_drop','Macro-F1 drop from clean'),('false_safe_rate','Suspicious messages predicted as ham')]:
        ax = results.pivot(index='scenario',columns='model',values=metric).reindex(SCENARIOS).plot.bar(figsize=(11,5),rot=25)
        ax.set_title(title); ax.set_ylabel(metric); ax.set_xlabel('Perturbation')
        ax.figure.tight_layout()
        ax.figure.savefig(figures / f'{metric}.png', dpi=config.FIGURE_DPI, bbox_inches='tight')
        plt.close(ax.figure)
    (out/'experiment_config.json').write_text(json.dumps(dict(seed=SEED,split=args.split,scenarios=SCENARIOS,models=list(models),typo_rates='per eligible word',max_length=128),indent=2))
    print('\nFINAL ROBUSTNESS SUMMARY\n',results.to_string(index=False))
    print('Metrics:', out)
    print('Figures:', figures)

if __name__=='__main__':
    main()
