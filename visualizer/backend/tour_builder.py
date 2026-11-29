import math

import numpy as np

from mlp import BinaryCrossentropy, Dataset, Metrics

from .utils import rounded


class TourBuilder:
    DEFAULT = {
        'layers': ['24', '24'], 'activation': 'sigmoid', 'weights_init': 'heUniform', 'optimizer': 'sgd',
        'learning_rate': '0.0314', 'batch_size': '8', 'epochs': '70', 'early_stopping': '0', 'seed': '42',
    }

    def __init__(self, session):
        self.s = session

    def ensure_model(self):
        if self.s.model is None:
            self.s.train_stream(dict(self.DEFAULT), lambda event, data: None)

    def pick(self, index):
        valid = self.s.valid
        if index not in (None, ''):
            return int(np.clip(int(index), 0, len(valid.frame) - 1))
        p = self.s.model.predict_proba(valid.X)[:, 1]
        candidates = np.flatnonzero((valid.y == 1) & (p > 0.6) & (p < 0.97))
        if not len(candidates):
            candidates = np.flatnonzero(valid.y == 1)
        return int(candidates[0]) if len(candidates) else 0

    def build(self, index=None):
        self.ensure_model()
        with self.s.lock:
            i = self.pick(index)
            model = self.s.model
            x_raw = self.s.valid.X[i:i + 1]
            y = int(self.s.valid.y[i])
            Y = Dataset.encode(np.array([y]))
            x = model.normalize(x_raw)
            P = model.forward(x)
            snapshot = [(layer.A_prev.copy(), layer.Z.copy(), layer.A.copy()) for layer in model.layers]
            dW, db = model.backward(Y)
            return {
                'config': self.config(),
                'example': {'index': i, 'id': str(self.s.valid.frame['id'].iloc[i]), 'label': Dataset.CLASSES[y]},
                'dataset': self.dataset(i),
                'split': self.split(),
                'normalize': self.normalize(x_raw[0]),
                'init': self.init(),
                'forward': self.forward(snapshot, P),
                'loss': self.loss(P, y),
                'backward': self.backward(snapshot, P, Y),
                'descent': self.descent(x, Y, dW, db),
                'training': self.training(),
                'predict': self.predict(),
                'save': self.save(),
            }

    def config(self):
        cfg, model = self.s.config, self.s.model
        return {
            'layer_sizes': model.layer_sizes, 'activation': model.activation, 'weights_init': model.weights_init,
            'optimizer': model.optimizer_name, 'learning_rate': float(cfg.get('learning_rate', 0.0314)),
            'batch_size': int(cfg.get('batch_size', 8)), 'epochs': int(cfg.get('epochs', 70)),
            'early_stopping': int(cfg.get('early_stopping', 0)), 'seed': int(cfg.get('seed', 42)),
        }

    def dataset(self, i):
        ds, row = self.s.dataset, self.s.valid.frame.iloc[i]
        names = ['radius_mean', 'texture_mean', 'area_mean', 'smoothness_mean', 'concave_points_worst']
        return {
            'rows': int(len(ds.frame)), 'columns': int(len(ds.frame.columns)), 'features': len(Dataset.FEATURES),
            'B': int((ds.y == 0).sum()), 'M': int((ds.y == 1).sum()),
            'sample': [{'name': n, 'value': float(row[n])} for n in names],
        }

    def split(self):
        cfg = self.s.split_cfg
        parts = {}
        for name, part in (('train', self.s.train), ('valid', self.s.valid)):
            parts[name] = {'rows': int(len(part.frame)), 'B': int((part.y == 0).sum()), 'M': int((part.y == 1).sum())}
        total = {c: parts['train'][c] + parts['valid'][c] for c in ('B', 'M')}
        return {'ratio': cfg['ratio'], 'seed': cfg['seed'], 'total': total, **parts}

    def normalize(self, x):
        model = self.s.model
        out = []
        for name in ('area_mean', 'smoothness_mean'):
            j = Dataset.FEATURES.index(name)
            out.append({'name': name, 'x': float(x[j]), 'mean': float(model.mean[j]), 'std': float(model.std[j]),
                        'z': float((x[j] - model.mean[j]) / model.std[j])})
        return out

    def init(self):
        model = self.s.model
        sizes = model.layer_sizes
        n_in, n_out = sizes[0], sizes[1]
        name = model.weights_init
        if name == 'heUniform':
            bound = math.sqrt(6 / n_in)
        elif name == 'heNormal':
            bound = math.sqrt(2 / n_in)
        else:
            bound = math.sqrt(6 / (n_in + n_out))
        pairs = [{'n_in': a, 'n_out': b, 'params': a * b + b} for a, b in zip(sizes[:-1], sizes[1:])]
        return {'name': name, 'n_in': n_in, 'n_out': n_out, 'bound': bound, 'layers': pairs,
                'total': sum(p['params'] for p in pairs)}

    def forward(self, snapshot, P):
        model = self.s.model
        layers = []
        for li, ((A_prev, Z, A), layer) in enumerate(zip(snapshot, model.layers)):
            j = 1 if layer.output else int(np.argmax(np.abs(Z[0])))
            products = A_prev[0] * layer.W[:, j]
            top = np.argsort(-np.abs(products))[:3]
            shown = float(products[top].sum())
            layers.append({
                'index': li, 'output': bool(layer.output), 'n_in': int(layer.W.shape[0]), 'n_out': int(layer.W.shape[1]),
                'neuron': j, 'bias': float(layer.b[0, j]), 'z': float(Z[0, j]), 'a': float(A[0, j]),
                'terms': [{'k': int(k), 'a': float(A_prev[0, k]), 'w': float(layer.W[k, j]), 'p': float(products[k])}
                          for k in top],
                'rest': float(products.sum() - shown), 'rest_count': int(len(products) - len(top)),
            })
        z = snapshot[-1][1][0]
        e = np.exp(z - z.max())
        softmax = {'z': rounded(z, 6), 'max': float(z.max()), 'exp': rounded(e, 6), 'sum': float(e.sum()),
                   'p': rounded(P[0], 6)}
        return {'layers': layers, 'softmax': softmax, 'activation': model.activation}

    def loss(self, P, y):
        p = P[0]
        return {'label': Dataset.CLASSES[y], 'y': y, 'p': rounded(p, 6), 'cce': float(-np.log(max(p[y], 1e-15))),
                'p_m': float(p[1]), 'bce': BinaryCrossentropy()(np.array([y]), np.array([p[1]]))}

    def backward(self, snapshot, P, Y):
        model = self.s.model
        out, hidden = model.layers[-1], model.layers[-2]
        A_hidden, Z_hidden = snapshot[-1][0][0], snapshot[-2][1][0]
        dZ = (P - Y)[0]
        k = int(np.argmax(np.abs(A_hidden * dZ[1])))
        dA = float(dZ @ out.W[k])
        deriv = float(hidden.activation.derivative(Z_hidden[k:k + 1])[0])
        return {
            'Y': rounded(Y[0], 1), 'P': rounded(P[0], 6), 'dZ': rounded(dZ, 6), 'k': k,
            'a_k': float(A_hidden[k]), 'z_k': float(Z_hidden[k]), 'dW_k1': float(A_hidden[k] * dZ[1]),
            'w_k': rounded(out.W[k], 6), 'dA_k': dA, 'deriv': deriv, 'dZ_k': dA * deriv,
            'hidden_index': len(model.layers) - 2,
        }

    def descent(self, x, Y, dW, db):
        model = self.s.model
        lr = float(self.s.config.get('learning_rate', 0.0314))
        k = int(np.argmax(np.abs(dW[-1][:, 1])))
        w, g = float(model.layers[-1].W[k, 1]), float(dW[-1][k, 1])
        saved = [(layer.W.copy(), layer.b.copy()) for layer in model.layers]
        before = float(-np.sum(Y * np.log(np.clip(model.forward(x), 1e-15, 1))))
        for layer, gw, gb in zip(model.layers, dW, db):
            layer.W = layer.W - lr * gw
            layer.b = layer.b - lr * gb
        after = float(-np.sum(Y * np.log(np.clip(model.forward(x), 1e-15, 1))))
        for layer, (W, b) in zip(model.layers, saved):
            layer.W, layer.b = W, b
        b1, b2, eps, lr_adam = 0.9, 0.999, 1e-8, 0.001
        m, v = (1 - b1) * g, (1 - b2) * g * g
        m_hat, v_hat = m / (1 - b1), v / (1 - b2)
        return {
            'k': k, 'w': w, 'grad': g, 'lr': lr, 'w_new': w - lr * g, 'loss_before': before, 'loss_after': after,
            'adam': {'g': g, 'm': m, 'v': v, 'm_hat': m_hat, 'v_hat': v_hat, 'lr': lr_adam,
                     'step': lr_adam * m_hat / (math.sqrt(v_hat) + eps), 'b1': b1, 'b2': b2},
        }

    def training(self):
        h = self.s.history
        rows = int(len(self.s.train.frame))
        batch = int(self.s.config.get('batch_size', 8))
        per_epoch = math.ceil(rows / batch)
        val = [r['val_loss'] for r in h]
        best = int(np.argmin(val)) + 1 if val else 0
        return {
            'rows': rows, 'batch': batch, 'per_epoch': per_epoch, 'epochs': len(h), 'updates': per_epoch * len(h),
            'loss': [round(r['loss'], 5) for r in h], 'val_loss': [round(v, 5) for v in val],
            'acc': [round(r['acc'], 5) for r in h], 'val_acc': [round(r['val_acc'], 5) for r in h],
            'best_epoch': best, 'best_val_loss': float(min(val)) if val else 0.0,
            'patience': int(self.s.config.get('early_stopping', 0)),
        }

    def predict(self):
        valid = self.s.valid
        P = self.s.model.predict_proba(valid.X)
        p, y = P[:, 1], valid.y
        pred = P.argmax(axis=1)
        terms = -(y * np.log(np.clip(p, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-15, 1)))
        picks = []
        for mask in ((y == 0) & (pred == 0), (y == 1) & (pred == 1)):
            idx = np.flatnonzero(mask)
            if len(idx):
                picks.append(int(idx[np.argsort(terms[idx])[len(idx) // 2]]))
        picks.append(int(np.argmax(terms)))
        bce = BinaryCrossentropy()(y, p)
        grade = next(g for limit, g in ((0.08, 5), (0.13, 4), (0.18, 3), (0.25, 2), (0.35, 1), (math.inf, 0))
                     if bce < limit)
        return {
            'rows': int(len(y)), 'bce': bce, 'sum_terms': float(terms.sum()), 'grade': grade,
            'accuracy': float((pred == y).mean()), 'metrics': Metrics(y, pred).values,
            'terms': [{'id': str(valid.frame['id'].iloc[i]), 'y': int(y[i]), 'p': float(p[i]), 'term': float(terms[i])}
                      for i in picks],
        }

    def save(self):
        model = self.s.model
        arrays = []
        for i, layer in enumerate(model.layers):
            arrays.append({'name': f'W{i}', 'shape': list(layer.W.shape)})
            arrays.append({'name': f'b{i}', 'shape': list(layer.b.shape)})
        n = model.layer_sizes[0]
        arrays += [{'name': 'mean', 'shape': [n]}, {'name': 'std', 'shape': [n]}]
        return {'arrays': arrays, 'topology': ['layer_sizes', 'activation', 'output_activation', 'weights_init',
                                               'optimizer', 'classes', 'features', 'training']}
