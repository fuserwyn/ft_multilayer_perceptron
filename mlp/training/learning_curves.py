from .history import History


class LearningCurves:
    def __init__(self, history, compare=None, best_epoch=None, current_name='current'):
        self.history = history
        self.compare = compare or []
        self.best_epoch = best_epoch
        self.current_name = current_name or 'current'

    def save(self, path, show):
        import matplotlib
        if not show:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        epochs = self.history['epoch']
        cur = self.current_name
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        # Current run: thick validation so it stays readable when other runs are overlaid.
        ax1.plot(epochs, self.history['loss'], color='#1f77b4', lw=1.6,
                 label=f'{cur} · train loss')
        ax1.plot(epochs, self.history['val_loss'], color='#ff7f0e', ls='--', lw=2.6,
                 label=f'{cur} · validation loss')
        ax1.set(title='Loss', xlabel='epochs', ylabel='loss')
        ax2.plot(epochs, self.history['acc'], color='#1f77b4', lw=1.6,
                 label=f'{cur} · train acc')
        ax2.plot(epochs, self.history['val_acc'], color='#ff7f0e', ls='--', lw=2.6,
                 label=f'{cur} · validation acc')
        ax2.set(title='Accuracy', xlabel='epochs', ylabel='accuracy')
        styles = (
            {'color': '#2ca02c', 'marker': 'o'},
            {'color': '#d62728', 'marker': 's'},
            {'color': '#9467bd', 'marker': '^'},
            {'color': '#8c564b', 'marker': 'D'},
        )
        compared = []
        for i, other in enumerate(self.compare):
            name = other.rsplit('/', 1)[-1].removesuffix('.csv')
            compared.append(name)
            prev = History.load(other)
            style = styles[i % len(styles)]
            markevery = max(1, len(prev['epoch']) // 12)
            if 'loss' in prev.columns:
                ax1.plot(prev['epoch'], prev['loss'], ls='-', lw=1.4, alpha=0.85,
                         markevery=markevery, markersize=4,
                         label=f'{name} · train loss', **style)
            ax1.plot(prev['epoch'], prev['val_loss'], ls=':', lw=1.8, markevery=markevery,
                     markersize=5, label=f'{name} · validation loss', **style)
            if 'acc' in prev.columns:
                ax2.plot(prev['epoch'], prev['acc'], ls='-', lw=1.4, alpha=0.85,
                         markevery=markevery, markersize=4,
                         label=f'{name} · train acc', **style)
            if 'val_acc' in prev.columns:
                ax2.plot(prev['epoch'], prev['val_acc'], ls=':', lw=1.8, markevery=markevery,
                         markersize=5, label=f'{name} · validation acc', **style)
        if self.best_epoch is not None:
            for ax in (ax1, ax2):
                ax.axvline(self.best_epoch, color='0.4', lw=0.8, ls=':',
                           label=f'best epoch {self.best_epoch}')
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        title = f'Learning Curves — current: {cur}'
        if compared:
            title += ' | compared: ' + ', '.join(compared)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        print(f"> learning curves saved to '{path}'")
        if show:
            plt.show()
