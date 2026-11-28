import numpy as np

from mlp import Dataset


class DatasetPrinter:
    RULE = "=" * 60

    def __init__(self, dataset, path):
        self.dataset = dataset
        self.path = path

    def banner(self, title):
        return [self.RULE, title, self.RULE]

    def loading(self):
        frame = self.dataset.frame
        return [
            "",
            f"1. Loading data from {self.path}...",
            f"   Loaded rows: {len(frame)}, columns: {len(frame.columns)}",
        ]

    def structure(self):
        frame = self.dataset.frame
        missing = frame.isna().sum()
        missing_text = str(missing[missing > 0]) if missing.sum() > 0 else "   No missing values!"
        return [
            "",
            "2. Checking data structure:",
            "   First 5 rows:",
            str(frame.head()),
            "",
            "   Data types:",
            str(frame.dtypes),
            "",
            "   Missing values:",
            missing_text,
        ]

    def target(self):
        diagnosis = self.dataset.frame['diagnosis']
        y = self.dataset.y
        return [
            "",
            "3. Analyzing target variable 'diagnosis':",
            str(diagnosis.value_counts()),
            "",
            "   Distribution:",
            str(diagnosis.value_counts(normalize=True) * 100),
            "",
            "4. Encoding diagnosis: M -> 1, B -> 0",
            "   After encoding:",
            f"{y.sum()} malignant, {(y == 0).sum()} benign",
        ]

    def features(self):
        X, y = self.dataset.X, self.dataset.y
        return [
            "",
            "5. Removing 'id' column (not needed for training)",
            f"   Remaining columns: {X.shape[1] + 1}",
            "",
            "6. Splitting into features (X) and target variable (y)",
            f"   X (features): shape {X.shape}",
            f"   y (labels): shape {y.shape}",
            f"   Sample labels: {y[:10]}",
            "",
            "7. Basic statistics on features:",
            f"   Min values: {X.min(axis=0)[:5]}...",
            f"   Max values: {X.max(axis=0)[:5]}...",
            f"   Mean values: {X.mean(axis=0)[:5]}...",
            f"   Std deviations: {X.std(axis=0)[:5]}...",
        ]

    def show(self):
        lines = self.banner("STEP 1: DATA EXPLORATION AND PREPARATION")
        lines.extend(self.loading())
        lines.extend(self.structure())
        lines.extend(self.target())
        lines.extend(self.features())
        lines.append("")
        lines.extend(self.banner("STEP 1 COMPLETED!"))
        lines.append("")
        lines.append("Next step: train/validation split and normalization")
        print("\n".join(lines))


class PredictionPrinter:
    def __init__(self, model, dataset, y, pred, p_malignant, metrics, bce):
        self.model = model
        self.dataset = dataset
        self.y = y
        self.pred = pred
        self.p_malignant = p_malignant
        self.metrics = metrics
        self.bce = bce

    def header(self, model_path, dataset_path):
        topology = " -> ".join(map(str, self.model.layer_sizes))
        return [
            f"model   : {model_path}  ({topology})",
            f"dataset : {dataset_path}  ({len(self.y)} examples)",
        ]

    def examples(self):
        ids = self.dataset.frame['id']
        lines = []
        for i, (truth, guess, p) in enumerate(zip(self.y, self.pred, self.p_malignant)):
            mark = 'ok' if truth == guess else 'WRONG'
            lines.append(
                f'  {ids.iloc[i]:>10}  true={Dataset.CLASSES[truth]}  pred={Dataset.CLASSES[guess]}'
                f'  P(M)={p:.4f}  {mark}'
            )
        return lines

    def scores(self):
        correct = int(np.sum(self.pred == self.y))
        accuracy = np.mean(self.pred == self.y)
        m = self.metrics
        return [
            "",
            f'binary cross-entropy : {self.bce:.4f}',
            f'accuracy             : {accuracy:.4f}  ({correct}/{len(self.y)})',
            f'precision (M)        : {m["precision"]:.4f}',
            f'recall    (M)        : {m["recall"]:.4f}',
            f'f1-score  (M)        : {m["f1"]:.4f}',
            "",
            'confusion matrix     pred B  pred M',
            f'             true B  {m["tn"]:>6}  {m["fp"]:>6}',
            f'             true M  {m["fn"]:>6}  {m["tp"]:>6}',
        ]

    def show(self, model_path, dataset_path, verbose=False, output=None):
        lines = self.header(model_path, dataset_path)
        if verbose:
            lines.extend(self.examples())
        lines.extend(self.scores())
        if output:
            lines.append("")
            lines.append(f"> predictions written to '{output}'")
        print("\n".join(lines))
