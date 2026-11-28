import contextlib
import io
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mlp import (MLP, Adam, BinaryCrossentropy, CategoricalCrossentropy, Dataset,  # noqa: E402
                 DenseLayer, EarlyStopping, History, LearningCurves, Metrics, Normalizer,
                 ReLU, SGD, Sigmoid, Softmax, Tanh, Trainer)
from mlp.initializers import INITIALIZERS  # noqa: E402

DATA = os.path.join(ROOT, 'data', 'data.csv')


def numeric_derivative(f, z, eps=1e-6):
    return (f(z + eps) - f(z - eps)) / (2 * eps)


def quiet(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue()


def toy_problem(n=200, seed=2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y, Dataset.encode(y)


# ---------------------------------------------------------------------------


class TestActivations:
    Z = np.array([-3.0, -0.5, 0.5, 2.0])

    def test_relu_values_and_derivative(self):
        relu = ReLU()
        assert np.array_equal(relu(np.array([-2.0, 0.0, 3.0])), [0.0, 0.0, 3.0])
        assert np.allclose(relu.derivative(self.Z), numeric_derivative(relu, self.Z))

    def test_tanh_values_and_derivative(self):
        tanh = Tanh()
        assert tanh(0.0) == 0.0
        assert np.allclose(tanh(self.Z), -tanh(-self.Z))  # odd function
        assert np.allclose(tanh.derivative(self.Z), numeric_derivative(tanh, self.Z), atol=1e-8)

    def test_sigmoid_range_and_symmetry(self):
        s = Sigmoid()(np.linspace(-50, 50, 101))
        assert np.all((s >= 0) & (s <= 1))
        assert np.allclose(s + s[::-1], 1.0)  # sigmoid(-z) = 1 - sigmoid(z)

    def test_softmax_is_shift_invariant(self):
        softmax = Softmax()
        Z = np.random.default_rng(0).normal(size=(4, 3))
        assert np.allclose(softmax(Z), softmax(Z + 123.0))

    def test_softmax_rows_are_independent(self):
        softmax = Softmax()
        Z = np.array([[0.0, 0.0], [10.0, -10.0]])
        P = softmax(Z)
        assert np.allclose(P[0], [0.5, 0.5])
        assert np.allclose(P[1], softmax(Z[1:2])[0])
        assert np.isfinite(softmax(np.array([[1e6, -1e6]]))).all()


class TestInitializers:
    def test_shapes(self):
        rng = np.random.default_rng(0)
        for name, init in INITIALIZERS.items():
            assert init(30, 24, rng).shape == (30, 24), name

    def test_uniform_bounds(self):
        rng = np.random.default_rng(0)
        he = INITIALIZERS['heUniform'](50, 40, rng)
        xavier = INITIALIZERS['xavierUniform'](50, 40, rng)
        assert np.abs(he).max() <= np.sqrt(6 / 50)
        assert np.abs(xavier).max() <= np.sqrt(6 / 90)

    def test_he_normal_std(self):
        W = INITIALIZERS['heNormal'](200, 400, np.random.default_rng(0))
        assert abs(W.std() - np.sqrt(2 / 200)) < 0.005
        assert abs(W.mean()) < 0.005

    def test_not_all_equal(self):
        # equal weights would keep every neuron of a layer identical (symmetry problem)
        for name, init in INITIALIZERS.items():
            W = init(10, 10, np.random.default_rng(1))
            assert len(np.unique(W)) == W.size, name


class TestDenseLayer:
    def make(self, output=False):
        return DenseLayer(4, 3, Sigmoid(), INITIALIZERS['heUniform'], np.random.default_rng(0), output)

    def test_forward_is_weighted_sum_then_activation(self):
        layer = self.make()
        layer.b = np.array([[0.1, -0.2, 0.3]])
        X = np.random.default_rng(1).normal(size=(5, 4))
        A = layer.forward(X)
        assert np.allclose(layer.Z, X @ layer.W + layer.b)
        assert np.allclose(A, Sigmoid()(layer.Z))

    def test_output_layer_uses_softmax(self):
        layer = self.make(output=True)
        A = layer.forward(np.random.default_rng(1).normal(size=(5, 4)))
        assert np.allclose(A.sum(axis=1), 1.0)

    def test_backward_shapes_and_values(self):
        layer = self.make()
        X = np.random.default_rng(2).normal(size=(5, 4))
        layer.forward(X)
        dZ = np.random.default_rng(3).normal(size=(5, 3))
        dW, db, dA_prev = layer.backward(dZ)
        assert dW.shape == layer.W.shape and db.shape == layer.b.shape and dA_prev.shape == X.shape
        assert np.allclose(dW, X.T @ dZ)
        assert np.allclose(db, dZ.sum(axis=0))
        assert np.allclose(dA_prev, dZ @ layer.W.T)


class TestLosses:
    def test_categorical_known_value(self):
        Y = np.array([[1.0, 0.0], [0.0, 1.0]])
        P = np.array([[0.5, 0.5], [0.5, 0.5]])
        assert np.isclose(CategoricalCrossentropy()(Y, P), np.log(2))

    def test_binary_known_value(self):
        assert np.isclose(BinaryCrossentropy()(np.array([1]), np.array([0.25])), -np.log(0.25))

    def test_no_infinity_on_certain_mistakes(self):
        assert np.isfinite(BinaryCrossentropy()(np.array([1, 0]), np.array([0.0, 1.0])))
        assert np.isfinite(CategoricalCrossentropy()(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])))

    def test_loss_is_never_negative(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 50)
        p = rng.uniform(size=50)
        assert BinaryCrossentropy()(y, p) >= 0

    def test_confident_mistake_costs_more(self):
        bce = BinaryCrossentropy()
        y = np.array([1])
        assert bce(y, np.array([0.01])) > bce(y, np.array([0.4])) > bce(y, np.array([0.9]))


class TestMetrics:
    def test_perfect_prediction(self):
        m = Metrics([0, 1, 1, 0], [0, 1, 1, 0])
        assert (m['precision'], m['recall'], m['f1']) == (1.0, 1.0, 1.0)

    def test_no_positive_prediction_does_not_divide_by_zero(self):
        m = Metrics([1, 1, 0], [0, 0, 0])
        assert (m['tp'], m['fn'], m['tn']) == (0, 2, 1)
        assert (m['precision'], m['recall'], m['f1']) == (0.0, 0.0, 0.0)

    def test_precision_recall_differ(self):
        m = Metrics([1, 1, 1, 0], [1, 0, 0, 0])
        assert m['precision'] == 1.0
        assert np.isclose(m['recall'], 1 / 3)
        assert np.isclose(m['f1'], 0.5)


class TestNormalizer:
    def test_fit_gives_zero_mean_unit_std(self):
        X = np.random.default_rng(0).normal(50, 7, size=(100, 4))
        n = Normalizer(4)
        n.fit(X)
        Xn = n.transform(X)
        assert np.allclose(Xn.mean(axis=0), 0, atol=1e-12)
        assert np.allclose(Xn.std(axis=0), 1)

    def test_constant_column_has_no_nan(self):
        X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        n = Normalizer(2)
        n.fit(X)
        Xn = n.transform(X)
        assert np.isfinite(Xn).all()
        assert np.allclose(Xn[:, 1], 0)

    def test_transform_uses_training_statistics(self):
        n = Normalizer(1)
        n.fit(np.array([[0.0], [2.0]]))     # mean 1, std 1
        assert np.allclose(n.transform(np.array([[3.0]])), [[2.0]])


class TestMLP:
    def test_rejects_bad_configuration(self):
        bad = [
            dict(layer_sizes=[3, 2]),
            dict(layer_sizes=[3, 4, 2], activation='nope'),
            dict(layer_sizes=[3, 4, 2], weights_init='nope'),
            dict(layer_sizes=[3, 4, 2], optimizer='nope'),
        ]
        for kwargs in bad:
            try:
                MLP(**kwargs)
            except ValueError:
                continue
            raise AssertionError(f'MLP({kwargs}) should raise ValueError')

    def test_hidden_layers_use_chosen_activation(self):
        model = MLP([3, 4, 4, 2], activation='relu')
        assert all(isinstance(layer.activation, ReLU) for layer in model.layers[:-1])
        assert model.layers[-1].output and not any(l.output for l in model.layers[:-1])

    def test_predict_outputs(self):
        model = MLP([3, 5, 5, 2], seed=0)
        X = np.random.default_rng(0).normal(size=(10, 3))
        P = model.predict_proba(X)
        pred = model.predict(X)
        assert np.allclose(P.sum(axis=1), 1.0)
        assert pred.shape == (10,) and set(np.unique(pred)) <= {0, 1}
        assert np.array_equal(pred, P.argmax(axis=1))

    def test_different_seeds_give_different_weights(self):
        a, b = MLP([3, 4, 4, 2], seed=1), MLP([3, 4, 4, 2], seed=2)
        assert not np.allclose(a.W[0], b.W[0])

    def test_output_gradient_is_p_minus_y(self):
        model = MLP([3, 4, 4, 2], seed=0)
        X = np.random.default_rng(0).normal(size=(6, 3))
        Y = Dataset.encode(np.array([0, 1, 1, 0, 1, 0]))
        P = model.forward(X)
        dW, db = model.backward(Y)
        assert np.allclose(db[-1], ((P - Y) / 6).sum(axis=0))

    def test_sgd_step_is_w_minus_lr_grad(self):
        model = MLP([3, 4, 4, 2], seed=0)
        X = np.random.default_rng(0).normal(size=(6, 3))
        Y = Dataset.encode(np.array([0, 1, 1, 0, 1, 0]))
        before_W = [W.copy() for W in model.W]
        before_b = [b.copy() for b in model.b]
        model.forward(X)
        dW, db = model.backward(Y)
        model.step(dW, db, 0.1)
        for W0, W1, g in zip(before_W, model.W, dW):
            assert np.allclose(W1, W0 - 0.1 * g)
        for b0, b1, g in zip(before_b, model.b, db):
            assert np.allclose(b1, b0 - 0.1 * g)

    def test_saved_file_contains_topology(self):
        model = MLP([3, 6, 5, 2], activation='tanh', weights_init='xavierUniform', optimizer='adam')
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'm.npz')
            model.save(path, extra={'epochs': 7})
            loaded = MLP.load(path)
        t = loaded.topology
        assert t['layer_sizes'] == [3, 6, 5, 2]
        assert t['activation'] == 'tanh' and t['output_activation'] == 'softmax'
        assert t['weights_init'] == 'xavierUniform' and t['optimizer'] == 'adam'
        assert t['classes'] == ['B', 'M'] and t['training'] == {'epochs': 7}

    def test_load_restores_normalization(self):
        model = MLP([2, 3, 3, 2])
        model.fit_normalization(np.array([[1.0, 10.0], [3.0, 30.0]]))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'm.npz')
            model.save(path)
            loaded = MLP.load(path)
        assert np.allclose(loaded.mean, [2.0, 20.0]) and np.allclose(loaded.std, [1.0, 10.0])


class TestOptimizers:
    def test_adam_first_step_has_size_lr(self):
        # after bias correction the first Adam update is lr * sign(grad) (up to eps)
        model = MLP([2, 3, 3, 2], optimizer='adam', seed=0)
        before = [W.copy() for W in model.W]
        dW = [np.full_like(W, 0.37) for W in model.W]
        db = [np.full_like(b, -2.0) for b in model.b]
        b_before = [b.copy() for b in model.b]
        model.step(dW, db, 0.01)
        for W0, W1 in zip(before, model.W):
            assert np.allclose(W0 - W1, 0.01, atol=1e-6)
        for b0, b1 in zip(b_before, model.b):
            assert np.allclose(b1 - b0, 0.01, atol=1e-6)

    def test_adam_keeps_state_between_steps(self):
        opt = Adam()
        model = MLP([2, 3, 3, 2], seed=0)
        grads = ([np.ones_like(W) for W in model.W], [np.ones_like(b) for b in model.b])
        opt.step(model.layers, *grads, 0.01)
        opt.step(model.layers, *grads, 0.01)
        assert opt.t == 2 and opt.ready

    def test_sgd_with_zero_gradient_changes_nothing(self):
        model = MLP([2, 3, 3, 2], seed=0)
        before = [W.copy() for W in model.W]
        SGD().step(model.layers, [np.zeros_like(W) for W in model.W],
                   [np.zeros_like(b) for b in model.b], 1.0)
        assert all(np.array_equal(a, b) for a, b in zip(before, model.W))


class TestEarlyStopping:
    def test_stops_after_patience_epochs_without_improvement(self):
        model = MLP([2, 3, 3, 2])
        early = EarlyStopping(patience=2)
        assert early.update(1, 0.5, model) is False
        assert early.update(2, 0.4, model) is False
        assert early.update(3, 0.45, model) is False
        assert early.update(4, 0.41, model) is True
        assert early.best_epoch == 2 and early.best == 0.4

    def test_improvement_resets_the_counter(self):
        model = MLP([2, 3, 3, 2])
        early = EarlyStopping(patience=2)
        early.update(1, 0.5, model)
        early.update(2, 0.6, model)
        early.update(3, 0.3, model)
        assert early.wait == 0 and early.best_epoch == 3

    def test_patience_zero_never_stops(self):
        model = MLP([2, 3, 3, 2])
        early = EarlyStopping(patience=0)
        early.update(1, 0.1, model)
        assert not any(early.update(e, 1.0, model) for e in range(2, 50))

    def test_restore_gives_back_best_weights(self):
        model = MLP([2, 3, 3, 2], seed=0)
        early = EarlyStopping(patience=1)
        early.update(1, 0.1, model)
        best = [W.copy() for W in model.W]
        model.W = [W + 1.0 for W in model.W]
        early.restore(model)
        assert all(np.array_equal(a, b) for a, b in zip(best, model.W))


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


class TestPrograms:
    def run(self, *args):
        return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                              timeout=300)

    def test_split_train_predict_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.run('app/split_data.py', '--dataset', DATA, '--out_dir', tmp, '--seed', '1')
            assert r.returncode == 0, r.stderr
            train, valid = os.path.join(tmp, 'data_train.csv'), os.path.join(tmp, 'data_valid.csv')
            assert os.path.exists(train) and os.path.exists(valid)

            model = os.path.join(tmp, 'model.npz')
            r = self.run('app/train_mlp.py', '--train', train, '--valid', valid, '--epochs', '15',
                         '--layer', '16', '8', '--model', model, '--plot', os.path.join(tmp, 'c.png'),
                         '--history', os.path.join(tmp, 'h.csv'), '--no_show')
            assert r.returncode == 0, r.stderr
            assert 'x_train shape' in r.stdout and 'epoch 15/15' in r.stdout
            assert os.path.exists(model)

            r = self.run('app/predict.py', '--model', model, '--dataset', valid,
                         '--output', os.path.join(tmp, 'p.csv'))
            assert r.returncode == 0, r.stderr
            line = next(l for l in r.stdout.splitlines() if l.startswith('binary cross-entropy'))
            bce = float(line.split(':')[1])
            assert bce < 0.2, f'binary cross-entropy too high: {bce}'
            assert os.path.exists(os.path.join(tmp, 'p.csv'))

    def test_train_from_single_dataset(self):
        # evaluator flow: evaluation.py -> data_training.csv / data_test.csv
        with tempfile.TemporaryDirectory() as tmp:
            model = os.path.join(tmp, 'model.npz')
            r = self.run('app/train_mlp.py', '--dataset', DATA, '--epochs', '3', '--model', model,
                         '--plot', os.path.join(tmp, 'c.png'), '--history', os.path.join(tmp, 'h.csv'),
                         '--no_show')
            assert r.returncode == 0, r.stderr
            assert 'x_train shape : (456, 30)' in r.stdout and 'x_valid shape : (113, 30)' in r.stdout
            r = self.run('app/predict.py', '--model', model, '--dataset', DATA)
            assert r.returncode == 0 and 'binary cross-entropy' in r.stdout, r.stderr

    def test_train_refuses_one_hidden_layer(self):
        r = self.run('app/train_mlp.py', '--layer', '24')
        assert r.returncode != 0 and 'at least two hidden layers' in r.stderr

    def test_train_refuses_bad_numbers(self):
        for args in (['--epochs', '0'], ['--learning_rate', '-1'], ['--batch_size', '0'],
                     ['--early_stopping', '-1'], ['--layer', '24', '0']):
            r = self.run('app/train_mlp.py', *args)
            assert r.returncode != 0, args

    def test_predict_reports_missing_files(self):
        r = self.run('app/predict.py', '--model', '/nonexistent/model.npz')
        assert r.returncode != 0 and 'error' in r.stderr

    def test_split_refuses_bad_ratio(self):
        r = self.run('app/split_data.py', '--valid_ratio', '1.5')
        assert r.returncode != 0


# ---------------------------------------------------------------------------


def main():
    suites = [v for k, v in globals().items() if k.startswith('Test') and isinstance(v, type)]
    total = failed = 0
    for suite in suites:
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
