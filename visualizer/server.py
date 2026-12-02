import argparse
import os
import socket
import sys
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visualizer.backend import Handler, Session  # noqa: E402
from visualizer.backend.utils import DATA  # noqa: E402


def busy(port):
    for family, host in ((socket.AF_INET, '127.0.0.1'), (socket.AF_INET6, '::1')):
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.3)
            try:
                if sock.connect_ex((host, port)) == 0:
                    return True
            except OSError:
                pass
    return False


def main():
    p = argparse.ArgumentParser(description='Step-by-step visualizer of the multilayer perceptron.')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8042)
    p.add_argument('--dataset', default=DATA)
    args = p.parse_args()
    if args.host != '0.0.0.0' and busy(args.port):
        sys.exit(f'error: port {args.port} is already used by another program (Docker?).\n'
                 f'       start on another port: make visual PORT={args.port + 1}')
    Handler.session = Session(args.dataset)
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        sys.exit(f'error: cannot listen on {args.host}:{args.port}: {e}')
    shown = '127.0.0.1' if args.host in ('0.0.0.0', '127.0.0.1') else args.host
    url = f'http://{shown}:{args.port}'
    print(f'visualizer running on {url}  (Ctrl+C to stop)\n'
          f'  explorer      {url}/\n'
          f'  presentation  {url}/tour.html\n'
          f'  3D            {url}/tour3d.html', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
