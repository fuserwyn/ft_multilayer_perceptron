class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.best = float('inf')
        self.best_epoch = 0
        self.wait = 0
        self._W = None
        self._b = None

    def update(self, epoch, val_loss, model):
        if val_loss < self.best:
            self.best = val_loss
            self.best_epoch = epoch
            self.wait = 0
            self._W = [W.copy() for W in model.W]
            self._b = [b.copy() for b in model.b]
            return False
        self.wait += 1
        return bool(self.patience) and self.wait >= self.patience

    def restore(self, model):
        model.W = self._W
        model.b = self._b
