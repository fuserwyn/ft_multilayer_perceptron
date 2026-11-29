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
