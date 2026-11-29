from .history import History


class LearningCurves:
    def __init__(self, history, compare=None, best_epoch=None):
        self.history = history
        self.compare = compare or []
        self.best_epoch = best_epoch

    def save(self, path, show):
        import matplotlib
        if not show:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        epochs = self.history['epoch']
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        ax1.plot(epochs, self.history['loss'], label='training loss')
        ax1.plot(epochs, self.history['val_loss'], '--', label='validation loss')
        ax1.set(title='Loss', xlabel='epochs', ylabel='loss')
        ax2.plot(epochs, self.history['acc'], label='training acc')
        ax2.plot(epochs, self.history['val_acc'], label='validation acc')
        ax2.set(title='Accuracy', xlabel='epochs', ylabel='accuracy')
        for other in self.compare:
            name = other.rsplit('/', 1)[-1].removesuffix('.csv')
            prev = History.load(other)
            ax1.plot(prev['epoch'], prev['val_loss'], label=f'{name} val_loss')
            if 'val_acc' in prev.columns:
                ax2.plot(prev['epoch'], prev['val_acc'], label=f'{name} val_acc')
        if self.best_epoch is not None:
            for ax in (ax1, ax2):
                ax.axvline(self.best_epoch, color='0.4', lw=0.8, ls=':', label=f'best epoch {self.best_epoch}')
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
            ax.legend()
        fig.suptitle('Learning Curves')
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        print(f"> learning curves saved to '{path}'")
        if show:
            plt.show()
