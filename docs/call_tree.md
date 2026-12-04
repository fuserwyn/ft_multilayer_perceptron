# Call tree of the project, with theory

[Русская версия](call_tree.ru.md)

Programs run in this order: **explore → split → train → predict**. The visualizer is separate.

```
data.csv ─► split ─► data_train.csv + data_valid.csv ─► train ─► saved_model.npz ─► predict
```

**How to read:** nesting means "called from inside". Each call says what it **does** and, where there is math, the **theory** behind it.

## Contents

- [0. Data exploration](#0-data-exploration-make-explore)
- [1. Split](#1-split-make-split)
- [2. Training](#2-training-make-train)
- [3. Prediction](#3-prediction-make-predict)
- [4. Visualizer](#4-visualizer-make-visual)

---

## 0. Data exploration: `make explore`

Optional. It trains nothing and saves nothing; it only prints facts about the dataset.

- [**prepare_data.py**](../app/prepare_data.py#L8-L9)
  - Does: entry point, calls `DatasetReport.main()`.

  - [**DatasetReport.main()**](../app/data/dataset_report.py#L16-L19)
    - Does: builds the path to `data/data.csv`, creates the report and shows it.

    - [**DatasetReport.\_\_init\_\_()**](../app/data/dataset_report.py#L9-L11)
      - Does: stores the path and loads the data.

      - [**Dataset.read()**](../mlp/data/dataset.py#L24-L30)
        - Does: reads the headerless CSV, names the columns and checks that `diagnosis` contains only `M` and `B`.
        - Theory: each row holds an `id`, a diagnosis (the label) and 30 features of cell nuclei. This is **supervised binary classification**: predict the class `y` from the features `X`.

    - [**DatasetReport.show()**](../app/data/dataset_report.py#L13-L14)
      - Does: hands the dataset to the printer. Computation is kept apart from output.

      - [**DatasetPrinter.show()**](../app/printers/dataset_printer.py#L71-L81)
        - Does: collects the lines of the report and prints them.
        - [loading()](../app/printers/dataset_printer.py#L11-L17): number of rows and columns.
        - [structure()](../app/printers/dataset_printer.py#L19-L34): first rows, types, missing values.
        - [target()](../app/printers/dataset_printer.py#L36-L50): how many M and B.
          - Theory: the classes are unbalanced (357 B and 212 M). A model that always answers "B" would already reach about 63% accuracy, so accuracy alone is not enough.
        - [features()](../app/printers/dataset_printer.py#L52-L69): min, max, mean and std of the features.
          - Theory: feature scales differ by orders of magnitude, so normalisation is needed later.

---

## 1. Split: `make split`

- [**split_data.py**](../app/split_data.py#L8-L9)
  - Does: entry point.

  - [**DataSplitter.main()**](../app/data/data_splitter.py#L29-L44)
    - Does: reads `--dataset`, `--valid_ratio` (0.2), `--seed` (42) and `--out_dir`, checks that the ratio is in (0, 1) and handles read errors.

    - [**DataSplitter.run()**](../app/data/data_splitter.py#L14-L26)
      - Does: reads, splits, saves both parts and prints their composition.
      - Theory: **train** is used to fit the weights, **validation** to check the network on examples it has never seen. Without it, learning cannot be told apart from memorising.

      - [**Dataset.read()**](../mlp/data/dataset.py#L24-L30)
        - Does: reads `data.csv`.

      - [**Dataset.stratified_split()**](../mlp/data/dataset.py#L49-L61)
        - Does: for each class separately, shuffles the indices and cuts off `round(n × ratio)` for validation, then shuffles both parts.
        - Theory: **stratification** keeps the share of M and B equal in both parts. With a random split a small validation set could end up skewed. The `seed` makes the split reproducible.
        - Numbers: B gives `round(357 × 0.2) = 71`, M gives `round(212 × 0.2) = 42`. So validation has 113 examples and train 456.

      - [**Dataset.save()**](../mlp/data/dataset.py#L63-L64)
        - Does: writes `data_train.csv` and `data_valid.csv` in the same format as the source file.

      - [**Dataset.counts()**](../mlp/data/dataset.py#L66-L67)
        - Does: counts M and B for printing.

---

## 2. Training: `make train`

- [**train_mlp.py**](../app/train_mlp.py#L8-L9)
  - Does: entry point.

  - [**TrainingProgram.main()**](../app/training/training_program.py#L124-L125)
    - Does: `parse()`, then `run()`.

    - [**parse()**](../app/training/training_program.py#L117-L121)
      - Does: creates the program object with checked arguments.

      - [**build_parser()**](../app/training/training_program.py#L72-L101)
        - Does: describes the options and their default values.
        - Theory: these are **hyperparameters**. A person sets them before training, unlike the weights, which the network finds by itself.

      - [**validate()**](../app/training/training_program.py#L104-L114)
        - Does: rejects fewer than two hidden layers and non-positive values.

    - [**run()**](../app/training/training_program.py#L64-L69)
      - Does: sets the order: data, check, network, training, saving.

### 2.1 Data

- [**load_sets()**](../app/training/training_program.py#L11-L23)
  - Does: reads the ready train and validation files, or splits a single file if `--dataset` is given. Prints the shapes.
  - [**Dataset.read()**](../mlp/data/dataset.py#L24-L30)
    - Does: loads a CSV.

- [**warn_learning_rate()**](../app/training/training_program.py#L25-L29)
  - Does: warns if Adam is selected and `learning_rate > 0.01`.
  - Theory: Adam normalises the step itself, so its η is usually around 0.001.

### 2.2 Building the network

- [**build_model()**](../app/training/training_program.py#L31-L38)
  - Does: assembles the sizes `30 → 24 → 24 → 2`, creates the network, computes mean and std.
  - Theory: a **multilayer perceptron** has an input layer, hidden layers and an output layer. Each neuron is connected to every neuron of the previous layer.

  - [**MLP.\_\_init\_\_()**](../mlp/network.py#L13-L38)
    - Does: checks the parameters, picks the activation, initializer and optimizer, creates the `Normalizer` and the list of layers. The last layer is marked as the output.
    - Theory: there are `30·24+24 + 24·24+24 + 24·2+2 = 1394` trainable parameters.

    - [**DenseLayer.\_\_init\_\_()**](../mlp/layers/dense_layer.py#L8-L15)
      - Does: creates the weight matrix `W (n_in × n_out)` and the bias vector `b (1 × n_out)`.
      - Theory: a weight says how strongly an input affects a neuron. A bias shifts the threshold at which the neuron reacts.

      - [**HeUniform**](../mlp/initializers/he_uniform.py#L5-L7)
        - Does: fills `W` with random numbers.
        - Theory: `W ~ U(−√(6/n_in), +√(6/n_in))`. If all weights were equal, the neurons of a layer would get identical gradients and stay identical (the **symmetry problem**). Dividing by `n_in` keeps the scale of the signal from layer to layer.

  - [**MLP.fit_normalization()**](../mlp/network.py#L74-L75)
    - [**Normalizer.fit()**](../mlp/data/normalizer.py#L9-L12)
      - Does: computes `μ` and `σ` of each of the 30 features on train. If `σ = 0`, 1 is used.
      - Theory: `μ = (1/m)·Σxᵢ`, `σ = √((1/m)·Σ(xᵢ−μ)²)`. On train only, otherwise information from validation would leak into training (**data leakage**).

### 2.3 Training

- [**train()**](../app/training/training_program.py#L40-L45)
  - Does: creates the trainer, encodes the labels, runs `fit`.

  - [**Trainer.\_\_init\_\_()**](../mlp/training/trainer.py#L10-L18)
    - Does: stores the settings, creates `EarlyStopping` and `History`.

  - [**Dataset.encode()**](../mlp/data/dataset.py#L41-L44)
    - Does: turns a label into a vector: B → `[1, 0]`, M → `[0, 1]`.
    - Theory: **one-hot** encoding. The output has two neurons, so the correct answer is also given as two numbers.

  - [**Trainer.fit()**](../mlp/training/trainer.py#L26-L52)
    - Does: the main training loop.

    - [**MLP.normalize()**](../mlp/network.py#L77-L78) → [**Normalizer.transform()**](../mlp/data/normalizer.py#L14-L15)
      - Does: normalises train once.
      - Theory: `x′ = (x − μ)/σ` (**z-score**). Large inputs saturate the sigmoid, its derivative becomes almost zero and learning stops.

    - [**Epoch and batch loop**](../mlp/training/trainer.py#L31-L37)
      - Does: shuffles the examples every epoch and goes through them in groups of 8.
      - Theory: an **epoch** is one pass over the whole train set. **Mini-batch gradient descent** averages the gradient over a few examples: faster than using the whole set and more stable than using one. Numbers: `⌈456/8⌉ = 57` batches, `57 × 70 = 3990` updates.

#### ① Feedforward

- [**MLP.forward()**](../mlp/network.py#L80-L84)
  - Does: passes the batch through the layers, first to last.
  - Theory: `A₀ = X`, `A_l = f(A_{l−1}·W_l + b_l)`. The output of one layer is the input of the next.

  - [**DenseLayer.forward()**](../mlp/layers/dense_layer.py#L17-L21)
    - Does: computes `Z` and `A` and **stores** `A_prev`, `Z`, `A` for the backward pass.
    - Theory: the weighted sum `z_j = Σ_k a_k·w_kj + b_j`, in matrix form `Z = A_prev·W + b`.

    - [**Sigmoid**](../mlp/activations/sigmoid.py#L8-L9) (hidden layers)
      - Does: `σ(z) = 1/(1+e^−z)`. The input is clipped to ±500 to avoid overflow.
      - Theory: **non-linearity**. Without it any number of layers collapses into one linear transformation. Values lie in (0, 1).

    - [**Softmax**](../mlp/activations/softmax.py#L8-L10) (output layer)
      - Does: `P_k = e^{z_k − max z} / Σ_j e^{z_j − max z}`.
      - Theory: turns the outputs into **probabilities**: all positive and summing to 1. Subtracting the maximum leaves the result unchanged but prevents overflow.

#### ② Backpropagation

- [**MLP.backward()**](../mlp/network.py#L86-L97)
  - Does: computes the gradients `dW` and `db` of all layers, moving from the output to the input.
  - Theory: we need `∂L/∂w` for every weight. The error depends on a weight through the chain `w → z → a → … → L`, so the **chain rule** is applied. Going backwards, derivatives already computed are reused.
  - [Output error](../mlp/network.py#L88): `δ = (P − Y)/m`.
    - Theory: the derivatives of softmax and cross-entropy are bulky on their own, but together they cancel down to "prediction minus truth". Dividing by `m` averages over the batch.

  - [**DenseLayer.backward()**](../mlp/layers/dense_layer.py#L23-L27)
    - Does: returns three values.
    - [`dW = A_prevᵀ · δ`](../mlp/layers/dense_layer.py#L24)
      - Theory: `∂L/∂w_kj = a_k · δ_j`. The more active the input and the larger the output error, the larger the gradient.
    - [`db = Σ δ`](../mlp/layers/dense_layer.py#L25)
      - Theory: the input of a bias is always 1.
    - [`dA_prev = δ · Wᵀ`](../mlp/layers/dense_layer.py#L26)
      - Theory: the error travels back along the same weights. A neuron of the previous layer receives the sum of the errors it contributed to.

  - [**Sigmoid.derivative()**](../mlp/activations/sigmoid.py#L11-L13)
    - Does: `σ′(z) = σ(z)·(1 − σ(z))`.
    - Theory: the [error of a hidden layer](../mlp/network.py#L96) is `δ_prev = dA_prev ⊙ σ′(Z_prev)`, where `⊙` is element-wise multiplication. The derivative is at most 0.25, so in deep sigmoid networks the gradient gradually vanishes.

#### ③ Weight update

- [**MLP.step()**](../mlp/network.py#L99-L100)
  - Does: hands the gradients to the selected optimizer.

  - [**SGD.step()**](../mlp/optimizers/sgd.py#L2-L5) (default)
    - Does: `W ← W − η·dW`, `b ← b − η·db`.
    - Theory: **gradient descent**. The gradient points where the error grows, so the step goes the opposite way. `η` (learning rate) sets the step length: too large overshoots the minimum, too small learns too slowly.

    - **How to read the gradient** (for every weight, on every mini-batch):
      1. Take its derivative `∂L/∂w` from backpropagation.
      2. Look at the sign, it gives the direction:

         | derivative `∂L/∂w` | what it means | what happens to the weight |
         |---|---|---|
         | positive | the weight grows → the loss grows | the weight **decreases** |
         | negative | the weight grows → the loss falls | the weight **increases** |
         | about 0 | the slope is flat | it hardly changes |

      3. Subtract the step: `w ← w − η·∂L/∂w`. The weight itself does not decide the direction, only the derivative does.

  - [**Adam.step()**](../mlp/optimizers/adam.py#L12-L31) (bonus, `--optimizer adam`)
    - Does: keeps, for every parameter, the average gradient and the average squared gradient.
    - Theory: `m ← β₁m + (1−β₁)g`, `v ← β₂v + (1−β₂)g²`, bias correction `m̂ = m/(1−β₁ᵗ)`, `v̂ = v/(1−β₂ᵗ)`, step `w ← w − η·m̂/(√v̂ + ε)`. `m` gives momentum, `v` adapts the step size of each weight.

#### ④ End of an epoch

- [**evaluate()**](../mlp/training/trainer.py#L20-L24): called for train and for validation.
  - Does: a forward pass without changing the weights; computes loss, accuracy and metrics.

  - [**CategoricalCrossentropy**](../mlp/losses/categorical_crossentropy.py#L7-L9)
    - Does: `L = −(1/m)·Σᵢ Σ_k Y_ik·log P_ik`.
    - Theory: the **loss function** measures the error as one number. It looks at the probability given to the correct class: at `p = 1` the loss is 0, as `p → 0` it grows without bound. Clipping `P` avoids `log 0`.

  - [**Metrics**](../mlp/metrics.py#L4-L18)
    - Does: computes TP, TN, FP, FN, precision, recall, F1. The positive class is M.
    - Theory: `precision = TP/(TP+FP)` is the share of predicted M that really are M. `recall = TP/(TP+FN)` is the share of real M that were found. `F1 = 2PR/(P+R)`. In medicine recall matters most: a missed tumour is worse than a false alarm.

- [**History.add()**](../mlp/training/history.py#L15-L23)
  - Does: records the metrics of the epoch.

- [**EarlyStopping.update()**](../mlp/training/early_stopping.py#L10-L19)
  - Does: if val_loss improved, copies the weights. Otherwise increases a counter and stops training once it reaches `patience`. Stopping is off by default (`patience = 0`).
  - Theory: **overfitting**: the train loss keeps falling while val_loss rises. The network memorises examples instead of the general pattern. On stopping, [restore()](../mlp/training/early_stopping.py#L21-L23) brings back the best weights.

### 2.4 Saving

- [**save_results()**](../app/training/training_program.py#L47-L62)
  - Does: saves the model, the history and the plots.

  - [**MLP.save()**](../mlp/network.py#L108-L124)
    - Does: writes the topology, weights, biases, `mean` and `std` to `saved_model.npz`.
    - Theory: this is enough to rebuild the network without training again.

  - [**History.save()**](../mlp/training/history.py#L25-L31)
    - Does: writes the per-epoch metrics to `training_history.csv`.

  - [**LearningCurves.save()**](../mlp/training/learning_curves.py#L10-L41)
    - Does: draws loss and accuracy for train and validation into `learning_curves.png`; with `--compare` adds earlier runs.
    - Theory: **learning curves** show whether the network learns (both loss curves fall) and whether it overfits (the curves drift apart).

---

## 3. Prediction: `make predict`

The weights do not change here and backpropagation is not called.

- [**predict.py**](../app/predict.py#L8-L9)
  - Does: entry point.

  - [**Predictor.main()**](../app/prediction/predictor.py#L31-L45)
    - Does: reads `--model`, `--dataset`, `--output`, `--verbose`, loads the model and the data.

    - [**MLP.load()**](../mlp/network.py#L127-L137)
      - Does: creates the network from the saved topology and puts in the weights, mean and std.

    - [**Dataset.read()**](../mlp/data/dataset.py#L24-L30)
      - Does: loads the CSV to evaluate.

    - [**Predictor.run()**](../app/prediction/predictor.py#L15-L28)
      - Does: predicts, computes the metrics and the loss; with `--output` writes a CSV.

      - [**MLP.predict_proba()**](../mlp/network.py#L102-L103)
        - Does: [normalize()](../mlp/network.py#L77-L78), then [forward()](../mlp/network.py#L80-L84).
        - Theory: the `μ` and `σ` from training are used. The predicted class is the neuron with the larger probability (`argmax`).

      - [**Metrics**](../mlp/metrics.py#L4-L18)
        - Does: confusion matrix, precision, recall, F1.

      - [**BinaryCrossentropy**](../mlp/losses/binary_crossentropy.py#L7-L9)
        - Does: `E = −(1/N)·Σ [yₙ·log pₙ + (1−yₙ)·log(1−pₙ)]`, where `p = P(M)`.
        - Theory: the evaluation formula of the subject. With two classes it equals categorical cross-entropy, because `P(B) = 1 − P(M)`.

      - [**PredictionPrinter.show()**](../app/printers/prediction_printer.py#L51-L59)
        - Does: prints the loss, accuracy, metrics and confusion matrix.

---

## 4. Visualizer: `make visual`

- [**server.main()**](../visualizer/server.py#L25)
  - Does: checks that the port (8042) is free, creates the session and starts the HTTP server.

  - [**Session.\_\_init\_\_()**](../visualizer/backend/session.py#L12-L20)
    - Does: reads the data and splits it (0.2, seed 42). There is no model yet.

  - [**Handler.do_GET()**](../visualizer/backend/handler.py#L30-L51)
    - Does: picks a method by the request path and returns JSON. Other requests serve static files.

    - `/api/dataset` → [**Session.overview()**](../visualizer/backend/session.py#L22-L49)
      - Does: feature statistics, histograms, correlation with the diagnosis.

    - `/api/train` → [**stream_training()**](../visualizer/backend/handler.py#L53-L81) → [**Session.train_stream()**](../visualizer/backend/session.py#L124-L171)
      - Does: trains the network and sends the metrics to the browser after every epoch.
      - Theory: this uses **Server-Sent Events**: the server pushes events over a single connection.
      - It has **its own training loop** and does not call `Trainer.fit`. The [forward](../visualizer/backend/session.py#L146), [backward](../visualizer/backend/session.py#L147) and [step](../visualizer/backend/session.py#L149) methods are the same.

    - `/api/tour` → [**TourBuilder.build()**](../visualizer/backend/tour_builder.py#L33-L59)
      - Does: trains the network if needed, takes one example and computes all the numbers of the presentation, including [backward](../visualizer/backend/tour_builder.py#L44).

    - `/api/code` → [**CodeIndex.lookup()**](../visualizer/backend/code_index.py#L30-L42)
      - Does: finds a class or method in the sources and returns its lines. Only project files can be read.

    - `/api/world` → [**Session.world()**](../visualizer/backend/session.py#L83)
      - Does: one forward pass and the values of all neurons for the 3D scene.

---

## One training step in one picture

```
X ─► Z = A·W + b ─► A = σ(Z) ─► … ─► P = softmax(Z) ─► L = −Σ Y·log P        forward
                                                            │
W ← W − η·dW ◄─ dW = A_prevᵀ·δ ◄─ δ_prev = (δ·Wᵀ) ⊙ σ′(Z) ◄─ δ = (P − Y)/m    backward
```
