import json
import sys
from http.server import SimpleHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

from .code_index import CodeIndex
from .tour_builder import TourBuilder
from .utils import STATIC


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
            '/api/tour': lambda: TourBuilder(s).build(q.get('index')),
            '/api/code': lambda: CodeIndex().lookup(q.get('ref', '')),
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
