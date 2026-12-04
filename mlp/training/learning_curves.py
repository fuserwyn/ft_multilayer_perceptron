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
        # Current run: thick validation so it stays readable when other runs are overlaid.
        ax1.plot(epochs, self.history['loss'], color='#1f77b4', lw=1.6, label='training loss')
        ax1.plot(epochs, self.history['val_loss'], color='#ff7f0e', ls='--', lw=2.6, label='validation loss')
        ax1.set(title='Loss', xlabel='epochs', ylabel='loss')
        ax2.plot(epochs, self.history['acc'], color='#1f77b4', lw=1.6, label='training acc')
        ax2.plot(epochs, self.history['val_acc'], color='#ff7f0e', ls='--', lw=2.6, label='validation acc')
        ax2.set(title='Accuracy', xlabel='epochs', ylabel='accuracy')
        styles = (
            {'color': '#2ca02c', 'marker': 'o'},
            {'color': '#d62728', 'marker': 's'},
            {'color': '#9467bd', 'marker': '^'},
            {'color': '#8c564b', 'marker': 'D'},
        )
        for i, other in enumerate(self.compare):
            name = other.rsplit('/', 1)[-1].removesuffix('.csv')
            prev = History.load(other)
            style = styles[i % len(styles)]
            markevery = max(1, len(prev['epoch']) // 12)
            ax1.plot(prev['epoch'], prev['val_loss'], ls=':', lw=1.8, markevery=markevery,
                     markersize=5, label=f'{name} val_loss', **style)
            if 'val_acc' in prev.columns:
                ax2.plot(prev['epoch'], prev['val_acc'], ls=':', lw=1.8, markevery=markevery,
                         markersize=5, label=f'{name} val_acc', **style)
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
