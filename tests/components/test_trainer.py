import numpy as np

from helpers import ROOT, quiet, toy_problem  # noqa: F401
from mlp import MLP, CategoricalCrossentropy, Trainer


class TestTrainer:
    def fit(self, epochs=5, early_stopping=0, seed=0):
        X, y, Y = toy_problem()
        model = MLP([2, 8, 8, 2], seed=seed)
        model.fit_normalization(X[:150])
        trainer = Trainer(model, CategoricalCrossentropy(), 0.5, 16, seed, epochs, early_stopping)
        history, out = quiet(trainer.fit, X[:150], Y[:150], X[150:], Y[150:])
        return model, trainer, history, out

    def test_one_history_row_and_one_line_per_epoch(self):
        _, _, history, out = self.fit(epochs=5)
        assert history['epoch'] == [1, 2, 3, 4, 5]
        lines = [l for l in out.splitlines() if l.startswith('epoch')]
        assert len(lines) == 5
        assert lines[0].startswith('epoch 1/5 - loss: ') and 'val_loss: ' in lines[0]

    def test_model_learns(self):
        _, _, history, _ = self.fit(epochs=20)
        assert history['loss'][-1] < history['loss'][0]
        assert history['val_loss'][-1] < history['val_loss'][0]
        assert history['val_acc'][-1] > 0.9

    def test_same_seed_same_result(self):
        a = self.fit(epochs=3, seed=5)[2]
        b = self.fit(epochs=3, seed=5)[2]
        assert a['val_loss'] == b['val_loss']

    def test_early_stopping_stops_and_restores_best(self):
        model, trainer, history, out = self.fit(epochs=500, early_stopping=3)
        assert len(history['epoch']) < 500
        assert 'early stopping' in out
        best = min(history['val_loss'])
        assert np.isclose(trainer.early.best, best)
        X, y, Y = toy_problem()
        assert np.isclose(CategoricalCrossentropy()(Y[150:], model.predict_proba(X[150:])), best)
