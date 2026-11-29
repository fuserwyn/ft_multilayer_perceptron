import os
import tempfile

import numpy as np

from helpers import ROOT, quiet  # noqa: F401
from mlp import History, LearningCurves, Metrics


class TestHistory:
    def fill(self, history, epochs=3):
        m = Metrics([1, 0], [1, 0])
        for e in range(1, epochs + 1):
            history.add(e, 1.0 / e, 1.5 / e, 0.5 + e / 10, 0.4 + e / 10, m, m)
        return history

    def test_save_and_load_round_trip(self):
        history = self.fill(History())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'h.csv')
            history.save(path)
            loaded = History.load(path)
        assert loaded['epoch'] == [1.0, 2.0, 3.0]
        assert np.allclose(loaded['val_loss'], history['val_loss'])
        assert set(loaded.columns) == set(history.columns)

    def test_load_rejects_wrong_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'bad.csv')
            with open(path, 'w') as f:
                f.write('a,b\n1,2\n')
            try:
                History.load(path)
            except ValueError:
                return
        raise AssertionError('History.load should reject a csv without epoch/val_loss')

    def test_learning_curves_image_is_written(self):
        history = self.fill(History(), epochs=5)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'old.csv')
            png_path = os.path.join(tmp, 'curves.png')
            self.fill(History(), epochs=4).save(csv_path)
            quiet(LearningCurves(history, compare=[csv_path], best_epoch=3).save, png_path, show=False)
            assert os.path.getsize(png_path) > 0
