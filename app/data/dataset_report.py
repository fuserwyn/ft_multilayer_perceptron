from pathlib import Path

from mlp import Dataset

from ..printers import DatasetPrinter


class DatasetReport:
    def __init__(self, path):
        self.path = path
        self.dataset = Dataset.read(path)

    def show(self):
        DatasetPrinter(self.dataset, self.path).show()

    @classmethod
    def main(cls):
        root = Path(__file__).resolve().parents[2]
        cls(root / 'data' / 'data.csv').show()
