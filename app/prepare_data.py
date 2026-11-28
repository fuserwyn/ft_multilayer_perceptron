import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlp import Dataset  # noqa: E402
from printer import DatasetPrinter  # noqa: E402


class DatasetReport:
    def __init__(self, path):
        self.path = path
        self.dataset = Dataset.read(path)

    def show(self):
        DatasetPrinter(self.dataset, self.path).show()

    @classmethod
    def main(cls):
        root = Path(__file__).resolve().parents[1]
        cls(root / 'data' / 'data.csv').show()


if __name__ == '__main__':
    DatasetReport.main()
