import argparse
import ast
import json
import os
import re
from collections import OrderedDict

import numpy as np

LABELS = ('recommended', 'not_recommended', 'no_idea')
AR_FIX = {'ي': 'ی', 'ى': 'ی', 'ك': 'ک', 'ە': 'ه'}
AR_FIX.update({chr(0x660 + i): chr(0x6F0 + i) for i in range(10)})
AR_FIX = str.maketrans(AR_FIX)
DROP_RE = re.compile('[ً-ٰٟـ‍‎‏‪-‮⁦-⁩﻿]')
ADV_PREFIX = 'نکات مثبت: '
DIS_PREFIX = 'نکات منفی: '
LIST_SEP = ' ، '


def normalize(text):
    s = '' if text is None else str(text)
    s = DROP_RE.sub('', s.translate(AR_FIX))
    s = re.sub('‌{2,}', '‌', s)
    s = re.sub('[ \t]+‌[ \t]*|‌[ \t]+', ' ', s)
    s = re.sub(r'([^\W\d_])\1{2,}', r'\1\1', s)
    s = re.sub(r'([^\w\s])\1{3,}', r'\1\1\1', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s.strip('‌ ')


def parse_list(value):
    if value is None:
        return ''
    if isinstance(value, (list, tuple)):
        return LIST_SEP.join(str(x).strip() for x in value if str(x).strip())
    v = str(value).strip()
    if len(v) <= 2 or v in ('nan', 'None', 'null'):
        return ''
    if v.startswith('['):
        for f in (json.loads, ast.literal_eval):
            try:
                items = f(v)
                if isinstance(items, (list, tuple)):
                    return LIST_SEP.join(str(x).strip() for x in items if str(x).strip())
            except Exception:
                pass
        return v.strip('[]')
    return v


def build_text(title='', body='', advantages='', disadvantages=''):
    adv = normalize(parse_list(advantages))
    dis = normalize(parse_list(disadvantages))
    parts = (normalize(title), normalize(body), ADV_PREFIX + adv if adv else '', DIS_PREFIX + dis if dis else '')
    return ' | '.join(p for p in parts if p)


def to_text(comment):
    if isinstance(comment, dict):
        return build_text(comment.get('title', ''), comment.get('body', ''),
                          comment.get('advantages', ''), comment.get('disadvantages', ''))
    return build_text(body=comment)


def cache_key(text):
    key = re.sub(r'[\W_]+', '', text)
    return key if key else re.sub(r'\s+', '', text)


class RecommendationClassifier:
    def __init__(self, model_dir=None, device=None, batch_size=64, cache_size=100_000):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = model_dir or os.environ.get('DIGIKALA_RECO_MODEL_DIR')
        if not model_dir:
            raise ValueError('model_dir is not set (argument or DIGIKALA_RECO_MODEL_DIR)')
        with open(os.path.join(model_dir, 'final_config.json'), encoding='utf-8') as f:
            cfg = json.load(f)
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.max_len = int(cfg.get('max_len', 128))
        self.bias = np.array(cfg['bias'], dtype=np.float32)
        self.T = float(cfg['calibration']['T'])
        self.cal_bias = np.array(cfg['calibration']['bias'], dtype=np.float32)
        self.labels = tuple(cfg.get('labels', LABELS))
        self.members = []
        for d, w in zip(cfg['dirs'], cfg['weights']):
            path = os.path.join(model_dir, d)
            tok = AutoTokenizer.from_pretrained(path)
            model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
            self.members.append((tok, model, float(w)))
        self.batch_size = batch_size
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _logp(self, texts):
        torch = self.torch
        out = np.zeros((len(texts), len(self.labels)), dtype=np.float32)
        order = np.argsort([-len(t) for t in texts], kind='stable')
        with torch.inference_mode():
            for tok, model, w in self.members:
                for s in range(0, len(order), self.batch_size):
                    idx = order[s:s + self.batch_size]
                    enc = tok([texts[i] for i in idx], truncation=True, max_length=self.max_len,
                              padding=True, return_tensors='pt').to(self.device)
                    enc.pop('token_type_ids', None)
                    logits = model(**enc).logits.float()
                    out[idx] += w * torch.log_softmax(logits, -1).cpu().numpy()
        return out

    def _result(self, lp):
        z = lp / self.T + self.cal_bias
        p = np.exp(z - z.max())
        p = p / p.sum()
        k = int(np.argmax(lp + self.bias))
        return {'label': self.labels[k], 'confidence': round(float(p[k]), 4),
                'probs': {l: round(float(v), 4) for l, v in zip(self.labels, p)}}

    def predict(self, comments):
        single = isinstance(comments, (str, dict))
        items = [comments] if single else list(comments)
        texts = [to_text(c) for c in items]
        keys = [cache_key(t) if t else None for t in texts]
        todo = {}
        for t, k in zip(texts, keys):
            if k is None:
                continue
            if k in self.cache:
                self.cache.move_to_end(k)
                self.hits += 1
            elif k not in todo:
                todo[k] = t
                self.misses += 1
            else:
                self.hits += 1
        if todo:
            lps = self._logp(list(todo.values()))
            for k, lp in zip(todo, lps):
                self.cache[k] = lp
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        res = []
        for t, k in zip(texts, keys):
            if k is None:
                res.append({'label': None, 'confidence': None, 'probs': None, 'text': t})
            else:
                res.append({**self._result(self.cache[k] if k in self.cache else self._logp([t])[0]), 'text': t})
        return res[0] if single else res

    def cache_stats(self):
        n = self.hits + self.misses
        return {'hits': self.hits, 'misses': self.misses, 'hit_rate': round(self.hits / n, 4) if n else 0.0,
                'size': len(self.cache)}


_DEFAULT = None


def predict_recommendation(comment, model_dir=None):
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = RecommendationClassifier(model_dir)
    return _DEFAULT.predict(comment)


def main():
    ap = argparse.ArgumentParser(description='Predict recommendation_status for Digikala comments')
    ap.add_argument('texts', nargs='+')
    ap.add_argument('--model-dir', default=None)
    args = ap.parse_args()
    clf = RecommendationClassifier(args.model_dir)
    for r in clf.predict(args.texts):
        print(json.dumps(r, ensure_ascii=False))


if __name__ == '__main__':
    main()
