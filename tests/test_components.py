import importlib
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)


def load_suites():
    folder = os.path.join(TESTS, 'components')
    suites = []
    for name in sorted(os.listdir(folder)):
        if name.startswith('test_') and name.endswith('.py'):
            module = importlib.import_module(f'components.{name[:-3]}')
            suites += [v for k, v in vars(module).items() if k.startswith('Test') and isinstance(v, type)]
    return suites


def main():
    total = failed = 0
    for suite in load_suites():
        instance = suite()
        print(suite.__name__)
        for name, method in vars(suite).items():
            if not name.startswith('test_'):
                continue
            total += 1
            try:
                method(instance)
                print(f'  ok    {name}')
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f'  FAIL  {name}: {type(e).__name__}: {e}')
    print(f'\n{total - failed}/{total} tests passed')
    return failed


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
