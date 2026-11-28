import argparse
import json
import os
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mlp import (MLP, BinaryCrossentropy, CategoricalCrossentropy, Dataset,  # noqa: E402
                 EarlyStopping, Metrics)

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
DATA = os.path.join(ROOT, 'data', 'data.csv')


def histogram(values, edges):
    counts, _ = np.histogram(values, bins=edges)
    return counts.tolist()


def rounded(a, digits=5):
    return np.round(np.asarray(a, dtype=float), digits).tolist()


class Session:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.dataset = Dataset.read(path)
        self.path = path
        self.train = self.valid = None
        self.model = None
        self.history = []
        self.config = {}
        self.split(0.2, 42)

    def overview(self):
        ds = self.dataset
        X, y = ds.X, ds.y
        features = []
        for j, name in enumerate(Dataset.FEATURES):
            col = X[:, j]
            edges = np.linspace(col.min(), col.max(), 21)
            corr = float(np.corrcoef(col, y)[0, 1])
            features.append({
                'name': name,
                'min': float(col.min()), 'max': float(col.max()),
                'mean': float(col.mean()), 'std': float(col.std()),
                'mean_B': float(col[y == 0].mean()), 'mean_M': float(col[y == 1].mean()),
                'corr': corr,
                'edges': rounded(edges),
                'hist_B': histogram(col[y == 0], edges),
                'hist_M': histogram(col[y == 1], edges),
            })
        head = ds.frame.head(8)
        return {
            'path': os.path.relpath(self.path, ROOT),
            'rows': int(len(ds.frame)),
            'columns': int(len(ds.frame.columns)),
            'counts': {'B': int((y == 0).sum()), 'M': int((y == 1).sum())},
            'missing': int(ds.frame.isna().sum().sum()),
            'head': {'columns': list(head.columns[:8]), 'rows': head.iloc[:, :8].astype(str).values.tolist()},
            'features': features,
        }

    def split(self, ratio, seed):
        self.train, self.valid = self.dataset.stratified_split(ratio, seed)
        self.split_cfg = {'ratio': ratio, 'seed': seed}
        self.model = None
        self.history = []
        part = lambda d: {'rows': int(len(d.frame)), 'B': int((d.y == 0).sum()), 'M': int((d.y == 1).sum())}
        return {'train': part(self.train), 'valid': part(self.valid), **self.split_cfg}

    def normalization(self, feature):
        Xtr = self.train.X
        mean = Xtr.mean(axis=0)
        std = np.where(Xtr.std(axis=0) == 0, 1, Xtr.std(axis=0))
        col = Xtr[:, feature]
        norm = (col - mean[feature]) / std[feature]
        raw_edges = np.linspace(col.min(), col.max(), 21)
        norm_edges = np.linspace(norm.min(), norm.max(), 21)
        Xn = (Xtr - mean) / std
        return {
            'feature': Dataset.FEATURES[feature],
            'mean': float(mean[feature]), 'std': float(std[feature]),
            'raw': {'edges': rounded(raw_edges), 'counts': histogram(col, raw_edges)},
            'norm': {'edges': rounded(norm_edges), 'counts': histogram(norm, norm_edges)},
            'scales_before': rounded(Xtr.std(axis=0), 4),
            'scales_after': rounded(Xn.std(axis=0), 4),
            'names': Dataset.FEATURES,
        }

    def weights(self):
        if self.model is None:
            return None
        return [{'W': rounded(layer.W, 4), 'b': rounded(layer.b[0], 4)} for layer in self.model.layers]

    def world(self, index):
        # One forward pass, unpacked so the 3D view can walk every neuron of this example.
        with self.lock:
            self.require_model()
            model = self.model
            n = len(self.valid.frame)
            index = int(np.clip(index, 0, n - 1))
            x_raw = self.valid.X[index:index + 1]
            y = int(self.valid.y[index])
            x = model.normalize(x_raw)
            P = model.forward(x)
            layers = [{
                'name': 'input',
                'kind': 'features',
                'labels': list(Dataset.FEATURES),
                'A': rounded(x[0], 5),
                'raw': rounded(x_raw[0], 5),
            }]
            for i, layer in enumerate(model.layers):
                count = int(layer.W.shape[1])
                if layer.output:
                    name, kind = 'output', 'softmax'
                    labels = ['P(B)', 'P(M)']
                else:
                    name, kind = f'hidden {i + 1}', model.activation
                    labels = [f'neuron {k}' for k in range(count)]
                layers.append({
                    'name': name, 'kind': kind, 'labels': labels,
                    'Z': rounded(layer.Z[0], 5), 'A': rounded(layer.A[0], 5),
                    'b': rounded(layer.b[0], 5), 'W': rounded(layer.W, 5),
                })
            return {
                'index': index,
                'id': str(self.valid.frame['id'].iloc[index]),
                'label': Dataset.CLASSES[y],
                'pred': Dataset.CLASSES[int(np.argmax(P[0]))],
                'P': rounded(P[0], 6),
                'valid_rows': n,
                'layers': layers,
            }

    def train_stream(self, cfg, emit):
        with self.lock:
            layers = [int(n) for n in cfg['layers']]
            model = MLP([30] + layers + [2], cfg['activation'], cfg['weights_init'], int(cfg['seed']),
                        cfg['optimizer'])
            model.fit_normalization(self.train.X)
            loss_fn = CategoricalCrossentropy()
            Xtr, Ytr = model.normalize(self.train.X), self.train.one_hot()
            Xva, Yva = self.valid.X, self.valid.one_hot()
            lr, batch, epochs = float(cfg['learning_rate']), int(cfg['batch_size']), int(cfg['epochs'])
            early = EarlyStopping(int(cfg['early_stopping']))
            rng = np.random.default_rng(int(cfg['seed']))
            self.model, self.history, self.config = model, [], cfg

            emit('start', {'layer_sizes': model.layer_sizes, 'weights': self.weights(),
                           'batches': int(np.ceil(len(Xtr) / batch)), 'train_rows': len(Xtr)})
            for epoch in range(1, epochs + 1):
                order = rng.permutation(len(Xtr))
                grad_sq = np.zeros(len(model.layers))
                steps = 0
                for start in range(0, len(order), batch):
                    idx = order[start:start + batch]
                    model.forward(Xtr[idx])
                    dW, db = model.backward(Ytr[idx])
                    grad_sq += [float((g ** 2).sum()) for g in dW]
                    model.step(dW, db, lr)
                    steps += 1
                P_tr = model.forward(Xtr)
                P_va = model.predict_proba(Xva)
                row = {
                    'epoch': epoch,
                    'loss': loss_fn(Ytr, P_tr), 'val_loss': loss_fn(Yva, P_va),
                    'acc': float((P_tr.argmax(1) == self.train.y).mean()),
                    'val_acc': float((P_va.argmax(1) == self.valid.y).mean()),
                    'grad_norm': rounded(np.sqrt(grad_sq / steps), 6),
                    'weight_norm': [float(np.abs(layer.W).mean()) for layer in model.layers],
                    'steps': steps,
                }
                self.history.append(row)
                payload = dict(row)
                if epoch % 5 == 0 or epoch == epochs:
                    payload['weights'] = self.weights()
                emit('epoch', payload)
                if early.update(epoch, row['val_loss'], model):
                    early.restore(model)
                    emit('early_stop', {'epoch': epoch, 'best_epoch': early.best_epoch, 'best': early.best})
                    break
            emit('done', {'weights': self.weights(), 'epochs_run': len(self.history)})

    def require_model(self):
        if self.model is None:
            raise ValueError('train the network first (step 5)')

    def walkthrough(self, index):
        self.require_model()
        model = self.model
        index = int(np.clip(index, 0, len(self.valid.frame) - 1))
        x_raw = self.valid.X[index:index + 1]
        y = int(self.valid.y[index])
        Y = Dataset.encode(np.array([y]))
        x = model.normalize(x_raw)
        P = model.forward(x)
        layers = []
        for i, layer in enumerate(model.layers):
            j = int(np.argmax(np.abs(layer.Z[0])))
            contrib = layer.A_prev[0] * layer.W[:, j]
            top = np.argsort(-np.abs(contrib))[:5]
            layers.append({
                'index': i,
                'kind': 'output (softmax)' if layer.output else f'hidden ({model.activation})',
                'Z': rounded(layer.Z[0], 4), 'A': rounded(layer.A[0], 4),
                'example': {
                    'neuron': j, 'bias': float(layer.b[0, j]), 'z': float(layer.Z[0, j]),
                    'a': float(layer.A[0, j]),
                    'terms': [{'input': int(k), 'a': float(layer.A_prev[0, k]), 'w': float(layer.W[k, j]),
                               'product': float(contrib[k])} for k in top],
                    'n_terms': int(len(contrib)),
                },
            })
        dW, db = model.backward(Y)
        dZ = (P - Y)
        back = []
        for i in range(len(model.layers) - 1, -1, -1):
            layer = model.layers[i]
            back.append({'index': i, 'dZ': rounded(dZ[0], 6), 'dW_norm': float(np.linalg.norm(dW[i])),
                         'db_norm': float(np.linalg.norm(db[i]))})
            if i > 0:
                prev = model.layers[i - 1]
                dZ = (dZ @ layer.W.T) * prev.activation.derivative(prev.Z)
        lr = float(self.config.get('learning_rate', 0.0314))
        last = model.layers[-1]
        k = int(np.argmax(np.abs(dW[-1][:, 0])))
        update = {'layer': len(model.layers) - 1, 'row': k, 'col': 0, 'lr': lr,
                  'w': float(last.W[k, 0]), 'grad': float(dW[-1][k, 0]),
                  'w_new': float(last.W[k, 0] - lr * dW[-1][k, 0])}
        return {
            'index': index, 'id': str(self.valid.frame['id'].iloc[index]),
            'label': Dataset.CLASSES[y], 'raw': rounded(x_raw[0], 4), 'norm': rounded(x[0], 4),
            'names': Dataset.FEATURES, 'layers': layers, 'P': rounded(P[0], 6),
            'loss': float(-np.log(max(P[0, y], 1e-15))), 'backward': back, 'update': update,
            'valid_rows': int(len(self.valid.frame)),
        }

    def prediction(self):
        self.require_model()
        proba = self.model.predict_proba(self.valid.X)
        p = proba[:, 1]
        pred = proba.argmax(axis=1)
        y = self.valid.y
        m = Metrics(y, pred)
        edges = np.linspace(0, 1, 21)
        ids = self.valid.frame['id'].astype(str).tolist()
        wrong = [{'index': int(i), 'id': ids[i], 'true': Dataset.CLASSES[y[i]],
                  'pred': Dataset.CLASSES[pred[i]], 'p': float(p[i])} for i in np.flatnonzero(pred != y)]
        terms = -(y * np.log(np.clip(p, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-15, 1)))
        worst = np.argsort(-terms)[:5]
        return {
            'bce': BinaryCrossentropy()(y, p), 'accuracy': float((pred == y).mean()),
            'metrics': m.values, 'rows': int(len(y)),
            'hist_B': histogram(p[y == 0], edges), 'hist_M': histogram(p[y == 1], edges),
            'edges': rounded(edges), 'wrong': wrong,
            'worst': [{'id': ids[i], 'true': Dataset.CLASSES[y[i]], 'p': float(p[i]), 'term': float(terms[i])}
                      for i in worst],
        }


class Handler(SimpleHTTPRequestHandler):
    session = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC, **kwargs)

    def log_message(self, fmt, *args):
        if '/api/' in self.path:
            sys.stderr.write('[api] ' + fmt % args + '\n')

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        s = self.session
        routes = {
            '/api/dataset': lambda: s.overview(),
            '/api/split': lambda: s.split(float(q.get('ratio', 0.2)), int(q.get('seed', 42))),
            '/api/normalize': lambda: s.normalization(int(q.get('feature', 0))),
            '/api/walkthrough': lambda: s.walkthrough(int(q.get('index', 0))),
            '/api/predict': lambda: s.prediction(),
            '/api/world': lambda: s.world(int(q.get('index', 0))),
        }
        if url.path == '/api/train':
            return self.stream_training(q)
        if url.path in routes:
            try:
                return self.send_json(routes[url.path]())
            except (ValueError, KeyError) as e:
                return self.send_json({'error': str(e)}, 400)
        return super().do_GET()

    def stream_training(self, q):
        cfg = {
            'layers': [n for n in q.get('layers', '24,24').split(',') if n.strip()],
            'activation': q.get('activation', 'sigmoid'),
            'weights_init': q.get('weights_init', 'heUniform'),
            'optimizer': q.get('optimizer', 'sgd'),
            'learning_rate': q.get('learning_rate', '0.0314'),
            'batch_size': q.get('batch_size', '8'),
            'epochs': q.get('epochs', '70'),
            'early_stopping': q.get('early_stopping', '0'),
            'seed': q.get('seed', '42'),
        }
        if len(cfg['layers']) < 2:
            return self.send_json({'error': 'at least two hidden layers are required'}, 400)
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()

        def emit(event, data):
            self.wfile.write(f'event: {event}\ndata: {json.dumps(data)}\n\n'.encode())
            self.wfile.flush()

        try:
            self.session.train_stream(cfg, emit)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as e:
            emit('failed', {'error': str(e)})


def main():
    p = argparse.ArgumentParser(description='Step-by-step visualizer of the multilayer perceptron.')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--dataset', default=DATA)
    args = p.parse_args()
    Handler.session = Session(args.dataset)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    shown = 'localhost' if args.host in ('0.0.0.0', '127.0.0.1') else args.host
    print(f'visualizer running on http://{shown}:{args.port}  (Ctrl+C to stop)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
