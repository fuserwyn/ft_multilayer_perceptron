import argparse
import os
import sys
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visualizer.backend import Handler, Session  # noqa: E402
from visualizer.backend.utils import DATA  # noqa: E402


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
