import os
import tempfile

import numpy as np

from helpers import ROOT, DATA  # noqa: F401
from mlp import Dataset


class TestDataset:
    def sample(self, tmp, n=40):
        path = os.path.join(tmp, 'sample.csv')
        with open(DATA) as src, open(path, 'w') as dst:
            dst.writelines(src.readlines()[:n])
        return path

    def test_read_shapes_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Dataset.read(self.sample(tmp))
        assert ds.X.shape == (40, 30) and ds.y.shape == (40,)
        assert set(np.unique(ds.y)) <= {0, 1}
        assert np.array_equal(ds.y, (ds.frame['diagnosis'] == 'M').to_numpy())

    def test_rejects_unknown_diagnosis(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.sample(tmp, n=3)
            with open(path) as f:
                text = f.read().replace(',M,', ',X,', 1).replace(',B,', ',X,', 1)
            with open(path, 'w') as f:
                f.write(text)
            try:
                Dataset.read(path)
            except ValueError:
                return
        raise AssertionError('Dataset.read should reject a diagnosis other than M/B')

    def test_missing_file_raises_oserror(self):
        try:
            Dataset.read('/nonexistent/data.csv')
        except OSError:
            return
        raise AssertionError('missing file should raise OSError')

    def test_one_hot(self):
        assert np.array_equal(Dataset.encode(np.array([0, 1, 1])), [[1, 0], [0, 1], [0, 1]])

    def test_stratified_split(self):
        ds = Dataset.read(DATA)
        train, valid = ds.stratified_split(0.2, seed=42)
        assert len(train.frame) + len(valid.frame) == len(ds.frame)
        assert set(train.frame['id']).isdisjoint(valid.frame['id'])
        ratio = ds.y.mean()
        assert abs(train.y.mean() - ratio) < 0.01 and abs(valid.y.mean() - ratio) < 0.01
        assert abs(len(valid.frame) / len(ds.frame) - 0.2) < 0.01

    def test_split_is_reproducible(self):
        ds = Dataset.read(DATA)
        a = ds.stratified_split(0.2, seed=1)[1].frame['id'].tolist()
        b = ds.stratified_split(0.2, seed=1)[1].frame['id'].tolist()
        c = ds.stratified_split(0.2, seed=2)[1].frame['id'].tolist()
        assert a == b and a != c

    def test_save_then_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Dataset.read(self.sample(tmp))
            out = os.path.join(tmp, 'copy.csv')
            ds.save(out)
            again = Dataset.read(out)
        assert np.allclose(again.X, ds.X) and np.array_equal(again.y, ds.y)
