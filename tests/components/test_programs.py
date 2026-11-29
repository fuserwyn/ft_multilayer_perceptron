import os
import subprocess
import sys
import tempfile

from helpers import ROOT, DATA  # noqa: F401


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
