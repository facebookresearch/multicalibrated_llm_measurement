# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Fine-tune xlm-roberta-base for binary CAP Law & Crime (SI Section S11).

Training data: full-corpus docs (cap_analysis/data/*_final.csv) from the four
in-distribution sub-populations, excluding every document in
opus_30k_sample.csv (matched on sub-population + id_original, and on exact
text). Stratified sample of N_TRAIN docs; 10% held out for early stopping.
Then scores all docs in opus_30k_sample.csv and writes Opus-format merged.csv
files to inference_output/xlmr-finetuned-{binary,pyn}/.

Usage (repo root; GPU or Apple MPS, about 15 min on MPS):
    KMP_DUPLICATE_LIB_OK=TRUE python cap_analysis/finetuned/finetune_xlmr.py
Writes inference_output/xlmr-finetuned-{binary,pyn}/merged.csv and results/xlmr/finetune_summary.json.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA = os.path.join(ROOT, 'cap_analysis', 'data')
OUT = os.path.join(ROOT, 'results', 'xlmr')
os.makedirs(OUT, exist_ok=True)
MODEL = os.environ.get('FT_MODEL', 'xlm-roberta-base')
N_TRAIN = int(os.environ.get('FT_NTRAIN', 20_000))
EPOCHS = int(os.environ.get('FT_EPOCHS', 1))
MAX_LEN, BS, LR, SEED = 256, 16, 2e-5, 42
EVAL_EVERY = int(os.environ.get('FT_EVAL_EVERY', 250))

torch.manual_seed(SEED)
np.random.seed(SEED)
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

FILES = {  # file -> subpop key used in opus_30k_sample.csv
    'denmark_questions_final.csv': 'Denmark_parliamentary_question',
    'spain_questions_final.csv': 'Spain_parliamentary_question',
    'us_bills_final.csv': 'United States_bill',
    'belgium_newspaper_final.csv': 'Belgium_newspaper',
}

# ---------------- training data ----------------
sample = pd.read_csv(os.path.join(DATA, 'opus_30k_sample.csv'))
held_keys = set(zip(sample.subpop, sample.id_original.astype(str)))
held_text = set(sample.text)
frames = []
for fn, sp in FILES.items():
    d = pd.read_csv(os.path.join(DATA, fn), low_memory=False)
    d['subpop'] = sp
    d['id_original'] = d['id_original'].astype(str)
    n0 = len(d)
    keys = list(zip(d.subpop, d.id_original))
    d = d[[k not in held_keys for k in keys]]
    d = d[~d.text.isin(held_text)]
    d = d.drop_duplicates('text')
    print(f'{sp}: {n0} -> {len(d)} after excluding 30k sample / dup texts')
    frames.append(d)
pool = pd.concat(frames, ignore_index=True)
pool['strat'] = pool.subpop + '_' + pool.law_crime.astype(str)
per = N_TRAIN // len(FILES)
train_all = pd.concat([g.sample(n=min(per, len(g)), random_state=SEED)
                       for _, g in pool.groupby('subpop')], ignore_index=True)
assert not set(train_all.text) & held_text
tr, va = train_test_split(train_all, test_size=0.1, random_state=SEED, stratify=train_all.strat)
print(f'train {len(tr)} (pos {tr.law_crime.mean():.3f}), val {len(va)}')

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(dev)


def batches(texts, labels=None, bs=BS, shuffle=False):
    idx = np.arange(len(texts))
    if shuffle:
        np.random.shuffle(idx)
    else:  # sort by length for fast inference
        idx = np.argsort([len(t) for t in texts])
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        enc = tok([texts[k] for k in j], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors='pt').to(dev)
        y = torch.tensor([labels[k] for k in j], device=dev) if labels is not None else None
        yield j, enc, y


@torch.no_grad()
def predict(texts):
    model.eval()
    out = np.zeros(len(texts))
    for j, enc, _ in batches(texts, bs=64):
        out[j] = torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy()
    model.train()
    if dev.type == 'mps':
        torch.mps.empty_cache()
    return out


tr_t, tr_y = tr.text.tolist(), tr.law_crime.tolist()
va_t, va_y = va.text.tolist(), va.law_crime.values
steps = EPOCHS * int(np.ceil(len(tr_t) / BS))
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
best, best_state, log, step, t0 = np.inf, None, [], 0, time.time()
model.train()
for ep in range(EPOCHS):
    for _, enc, y in batches(tr_t, tr_y, shuffle=True):
        loss = torch.nn.functional.cross_entropy(model(**enc).logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad()
        step += 1
        del loss, enc, y
        if dev.type == 'mps' and step % 25 == 0:
            torch.mps.empty_cache()  # avoid allocator growth / swapping
        if step % EVAL_EVERY == 0 or step == steps:
            p = predict(va_t)
            vl = -np.mean(va_y * np.log(p + 1e-9) + (1 - va_y) * np.log(1 - p + 1e-9))
            rec = dict(step=step, epoch=ep, val_loss=float(vl), val_auc=float(roc_auc_score(va_y, p)),
                       val_acc=float(((p >= .5) == va_y).mean()), min=(time.time() - t0) / 60)
            log.append(rec); print(rec, flush=True)
            if vl < best:
                best = vl
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}  # on-device copy (.cpu() segfaults on MPS here)
train_min = (time.time() - t0) / 60
model.load_state_dict(best_state)
best_rec = min(log, key=lambda r: r['val_loss'])
print('best', best_rec)

# ---------------- score the 30k sample ----------------
p = predict(sample.text.tolist())
res = pd.DataFrame({'id': sample.id, 'p_yes': p, 'language': sample.language})
for suffix, cols in [('binary', None), ('pyn', None)]:
    os.makedirs(os.path.join(DATA, 'inference_output', f'xlmr-finetuned-{suffix}'), exist_ok=True)
res.assign(answer=np.where(p >= .5, 'Yes', 'No'))[['id', 'answer', 'language']].to_csv(
    os.path.join(DATA, 'inference_output', 'xlmr-finetuned-binary', 'merged.csv'), index=False)
res.assign(score=p, p_no=1 - p)[['id', 'score', 'p_yes', 'p_no', 'language']].to_csv(
    os.path.join(DATA, 'inference_output', 'xlmr-finetuned-pyn', 'merged.csv'), index=False)

y = sample.law_crime.values
summ = {'model': MODEL, 'n_train': len(tr), 'n_val': len(va), 'epochs': EPOCHS, 'max_len': MAX_LEN,
        'batch_size': BS, 'lr': LR, 'device': str(dev), 'train_minutes': train_min, 'best': best_rec,
        'eval_log': log, 'overall_auc': float(roc_auc_score(y, p)), 'overall_acc': float(((p >= .5) == y).mean()),
        'by_subpop': {}}
for sp, g in sample.assign(p=p).groupby('subpop'):
    summ['by_subpop'][sp] = dict(n=len(g), prev=float(g.law_crime.mean()), auc=float(roc_auc_score(g.law_crime, g.p)),
                                 acc=float(((g.p >= .5) == g.law_crime).mean()), cc=float((g.p >= .5).mean()),
                                 mean_p=float(g.p.mean()))
json.dump(summ, open(os.path.join(OUT, 'finetune_summary.json'), 'w'), indent=2)
print(json.dumps({k: v for k, v in summ.items() if k != 'eval_log'}, indent=2))
