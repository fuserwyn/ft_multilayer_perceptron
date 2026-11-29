import numpy as np


from ..metrics import Metrics
from .early_stopping import EarlyStopping
from .history import History


class Trainer:
    def __init__(self, model, loss, learning_rate, batch_size, seed, epochs, early_stopping=0):
        self.model = model
        self.loss = loss
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.seed = seed
        self.epochs = epochs
        self.early = EarlyStopping(early_stopping)
        self.history = History()

    def evaluate(self, X, Y):
        P = self.model.predict_proba(X)
        pred = P.argmax(axis=1)
        y = Y.argmax(axis=1)
        return self.loss(Y, P), float(np.mean(pred == y)), Metrics(y, pred)

    def fit(self, X_train, Y_train, X_valid, Y_valid):
        Xn_train = self.model.normalize(X_train)
        rng = np.random.default_rng(self.seed)
        width = len(str(self.epochs))

        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(Xn_train))
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                self.model.forward(Xn_train[batch])
                dW, db = self.model.backward(Y_train[batch])
                self.model.step(dW, db, self.learning_rate)

            loss, acc, train_m = self.evaluate(X_train, Y_train)
            val_loss, val_acc, valid_m = self.evaluate(X_valid, Y_valid)
            self.history.add(epoch, loss, val_loss, acc, val_acc, train_m, valid_m)
            print(f'epoch {epoch:0{width}d}/{self.epochs} - loss: {loss:.4f} - val_loss: {val_loss:.4f}'
                  f' - acc: {acc:.4f} - val_acc: {val_acc:.4f}'
                  f' - val_precision: {valid_m["precision"]:.4f} - val_recall: {valid_m["recall"]:.4f}'
                  f' - val_f1: {valid_m["f1"]:.4f}')

            if self.early.update(epoch, val_loss, self.model):
                self.early.restore(self.model)
                print(f'> early stopping at epoch {epoch}: val_loss did not improve for {self.early.wait} epochs')
                print(f'> restoring weights from epoch {self.early.best_epoch} (val_loss {self.early.best:.4f})')
                break
        return self.history
