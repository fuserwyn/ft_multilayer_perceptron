import csv


class History:
    def __init__(self):
        self.columns = {
            'epoch': [], 'loss': [], 'val_loss': [], 'acc': [], 'val_acc': [],
            'precision': [], 'recall': [], 'f1': [],
            'val_precision': [], 'val_recall': [], 'val_f1': [],
        }

    def __getitem__(self, key):
        return self.columns[key]

    def add(self, epoch, loss, val_loss, acc, val_acc, train_metrics, valid_metrics):
        self.columns['epoch'].append(epoch)
        self.columns['loss'].append(loss)
        self.columns['val_loss'].append(val_loss)
        self.columns['acc'].append(acc)
        self.columns['val_acc'].append(val_acc)
        for key in ('precision', 'recall', 'f1'):
            self.columns[key].append(train_metrics[key])
            self.columns[f'val_{key}'].append(valid_metrics[key])

    def save(self, path):
        keys = list(self.columns)
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in zip(*[self.columns[k] for k in keys]):
                writer.writerow(dict(zip(keys, row)))

    @classmethod
    def load(cls, path):
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows or 'epoch' not in rows[0] or 'val_loss' not in rows[0]:
            raise ValueError(f'{path}: expected a history csv with epoch and val_loss columns')
        history = cls()
        history.columns = {k: [float(row[k]) for row in rows] for k in rows[0]}
        return history
