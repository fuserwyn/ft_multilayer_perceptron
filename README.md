# Multilayer Perceptron

A multilayer perceptron written **from scratch with numpy** (no machine-learning library).
It reads measurements of breast cell nuclei and predicts whether a tumour is
**malignant (M)** or **benign (B)**.

![Visualizer: network and training](docs/screenshots/training.png)

## Contents

1. [The dataset](#1-the-dataset)
2. [Project layout](#2-project-layout)
3. [Quick start](#3-quick-start)
4. [How the pipeline works, step by step](#4-how-the-pipeline-works-step-by-step)
5. [The algorithm in detail](#5-the-algorithm-in-detail)
6. [Bonuses](#6-bonuses)
7. [Visualizer (local or in Docker)](#7-visualizer-local-or-in-docker)
8. [Tests](#8-tests)
9. [Results](#9-results)
10. [Evaluation checklist](#10-evaluation-checklist)
11. [Questions asked at the defense](#11-questions-asked-at-the-defense)

---

See also: [call tree of the project with theory](docs/call_tree.md).

## 1. The dataset

`data/data.csv` is the **Wisconsin Diagnostic Breast Cancer** dataset provided with the subject:
569 rows, 32 columns, no header, no missing values.

| column | content |
|---|---|
| 1 | `id`: patient sample number (not used for learning) |
| 2 | `diagnosis`: the label to predict, `M` (malignant, 212 rows, 37%) or `B` (benign, 357 rows, 63%) |
| 3–32 | 30 real-valued features computed from a digitised image of a fine-needle aspirate of a breast mass |

The 30 features are **10 characteristics of the cell nuclei**, each given three times:
the **mean** over all nuclei in the image, the **standard error** (`_se`) and the **worst**
(mean of the three largest values):

| characteristic | meaning |
|---|---|
| radius | mean distance from the centre to the border |
| texture | standard deviation of grey-scale values |
| perimeter, area | size of the nucleus |
| smoothness | local variation in radius lengths |
| compactness | perimeter² / area − 1 |
| concavity | severity of concave portions of the contour |
| concave points | number of concave portions of the contour |
| symmetry | symmetry of the nucleus |
| fractal dimension | "coastline approximation" − 1 |

The raw values have very different scales (area ≈ 100–2500, smoothness ≈ 0.05–0.16), which is why the
data must be **normalised** before training. Malignant nuclei are larger and more irregular: the most
informative features are `concave_points_worst`, `perimeter_worst`, `concave_points_mean` and
`radius_worst` (correlation with the label ≈ 0.78–0.79).

`python3 app/prepare_data.py` (or `make explore`) prints an analysis of the file: shape, types,
missing values, class balance and basic statistics.

## 2. Project layout

```
ft_multilayer_perceptron/
├── data/data.csv                     dataset from the subject
├── mlp/                              the neural network library (numpy only, one class per module)
│   ├── network.py                    MLP: layers, forward, backward, step, predict, save/load
│   ├── metrics.py                    Metrics: confusion counts, precision, recall, F1
│   ├── data/
│   │   ├── dataset.py                Dataset: read/validate the CSV, one-hot labels, stratified split
│   │   └── normalizer.py             Normalizer: z-score fitted on the training set
│   ├── activations/
│   │   ├── activation.py             Activation: base class (call + derivative)
│   │   ├── sigmoid.py, tanh.py, relu.py
│   │   └── softmax.py                Softmax of the output layer
│   ├── initializers/                 he_uniform.py, he_normal.py, xavier_uniform.py
│   ├── layers/dense_layer.py         DenseLayer: forward Z = A·W + b, backward dW, db, dA
│   ├── losses/                       categorical_crossentropy.py, binary_crossentropy.py
│   ├── optimizers/                   sgd.py, adam.py
│   └── training/                     trainer.py, early_stopping.py, history.py, learning_curves.py
├── app/                              the programs required by the subject
│   ├── split_data.py                 program 1 (entry point -> app/data/data_splitter.py)
│   ├── train_mlp.py                  program 2 (entry point -> app/training/training_program.py)
│   ├── predict.py                    program 3 (entry point -> app/prediction/predictor.py)
│   ├── prepare_data.py               dataset exploration (entry point -> app/data/dataset_report.py)
│   ├── data/                         DataSplitter, DatasetReport
│   ├── training/                     TrainingProgram: argument parsing, validation, training run
│   ├── prediction/                   Predictor
│   └── printers/                     DatasetPrinter, PredictionPrinter (console output)
├── visualizer/
│   ├── server.py                     entry point
│   ├── backend/                      Handler (HTTP routes), Session, TourBuilder, CodeIndex
│   └── static/                       explorer (index), presentation (tour, tour3d), source viewer (code), 3D walk (world)
├── tests/                            unit tests (tests/components), gradient check, end-to-end tests
├── docs/                             subject and screenshots
├── Dockerfile, requirements.txt, Makefile
```

## 3. Quick start

```bash
make install        # numpy, pandas, matplotlib (requirements.txt)
make split          # program 1
make train          # program 2  (metrics every epoch, then the learning curves window)
make predict        # program 3  (binary cross-entropy on the validation set)
make test
make visual         # web visualizer on http://127.0.0.1:8042 (presentation: /tour.html, in 3D: /tour3d.html)
```

The same commands without `make`:

```bash
python3 app/split_data.py --dataset data/data.csv --valid_ratio 0.2 --seed 42
python3 app/train_mlp.py  --layer 24 24 --epochs 70 --learning_rate 0.0314 --batch_size 8
python3 app/predict.py    --model saved_model.npz --dataset data/data_valid.csv
```

### Training options

```bash
python3 app/train_mlp.py --layer 24 24 24 --epochs 84 --loss categoricalCrossentropy \
                         --batch_size 8 --learning_rate 0.0314
```

| option | default | meaning |
|---|---|---|
| `--train`, `--valid` | `data/data_train.csv`, `data/data_valid.csv` | the two parts written by `split_data.py` |
| `--dataset FILE` | – | instead of `--train/--valid`: one CSV, split here with `--valid_ratio` |
| `--layer N N …` | `24 24` | hidden layer sizes, **at least two** |
| `--epochs` | 70 | full passes over the training set |
| `--batch_size` | 8 | examples per gradient step |
| `--learning_rate` | 0.0314 | step size of gradient descent |
| `--activation` | `sigmoid` | hidden activation: `sigmoid`, `tanh`, `relu` (the output is always softmax) |
| `--weights_init` | `heUniform` | `heUniform`, `heNormal`, `xavierUniform` |
| `--loss` | `categoricalCrossentropy` | training loss |
| `--optimizer` | `sgd` | `sgd` or `adam` (bonus) |
| `--early_stopping P` | 0 (off) | stop after P epochs without validation improvement (bonus) |
| `--seed` | 42 | weights initialisation and shuffling |
| `--model` | `saved_model.npz` | where the model is saved |
| `--history` | `training_history.csv` | metrics of every epoch (bonus) |
| `--compare A.csv …` | – | draw earlier runs on the same graphs (bonus) |
| `--no_show` | – | save the curves to `learning_curves.png` without opening a window |

`predict.py` options: `--model`, `--dataset`, `--output preds.csv` (write every prediction), `-v` (print them).

### What the model file contains

`saved_model.npz` stores everything needed to predict, nothing is hard-coded:
- the **topology**: layer sizes, hidden activation, output activation (softmax), initialiser, optimizer, classes, feature names, training parameters;
- the **weights** `W0…Wn` and **biases** `b0…bn` of every layer;
- the **normalisation** `mean` and `std`, computed on the training set.

## 4. How the pipeline works, step by step

```
data.csv ──► 1. split ──► data_train.csv ──► 2. train ──► saved_model.npz ──► 3. predict ──► BCE
                     └──► data_valid.csv ────────┘  (validation every epoch)      ▲
                                                                                 any CSV
```

### Step 1. Split (`app/split_data.py`)
1. Read the CSV and check that every diagnosis is `M` or `B`.
2. Separate the row indices of each class.
3. Shuffle each class with the seed, take `valid_ratio` of each class for validation (stratified split).
4. Write `data/data_train.csv` (456 rows) and `data/data_valid.csv` (113 rows), in the raw format.

The validation set is never used to update the weights: it measures how the model behaves on unknown examples.

### Step 2. Training (`app/train_mlp.py`)
1. Load the two sets, print `x_train shape` and `x_valid shape`.
2. Build the network `30 → hidden… → 2`, initialise the weights with the chosen initialiser and the seed.
3. Learn the normalisation (`mean`, `std` of every feature) **on the training set only**.
4. For each epoch:
   1. shuffle the training set and cut it into mini-batches;
   2. for each mini-batch: **feedforward → loss → backpropagation → gradient descent step**;
   3. measure loss, accuracy, precision, recall and F1 on both sets and print the epoch line
      `epoch 07/70 - loss: 0.1532 - val_loss: 0.1610 - acc: … - val_acc: …`;
   4. with early stopping, keep the best weights and stop when the validation loss stalls.
5. Save the model (topology + weights + normalisation), the history CSV, and display the two learning curves (loss and accuracy, training and validation).

### Step 3. Prediction (`app/predict.py`)
1. Load the model file: rebuild the network from the topology, put back the weights and the normalisation.
2. Load the dataset given with `--dataset` (any CSV in the original format).
3. Normalise it with the saved `mean`/`std`, run feedforward, get `P(B), P(M)` for every row.
4. Predict the class with the highest probability.
5. Evaluate with the **binary cross-entropy** of the subject and print accuracy, precision, recall, F1 and the confusion matrix.

## 5. The algorithm in detail

### Notation
- `m`: number of examples in a batch; `X`: batch of shape `(m, 30)`, one example per row.
- Layer `l` has `n_in` inputs and `n_out` neurons: weights `W[l]` of shape `(n_in, n_out)`, bias `b[l]` of shape `(1, n_out)`.
- `Z[l]`: weighted sums of layer `l`; `A[l]`: its outputs (activations); `A[0] = X`.
- `Y`: one-hot labels, `B → [1, 0]`, `M → [0, 1]`; `P`: output probabilities.

### 5.1 Preprocessing: z-score normalisation
```
x' = (x − mean) / std          mean, std: per feature, training set only (std = 0 → 1)
```
After it every feature has mean 0 and standard deviation 1, so no feature dominates the weighted sums
and gradient descent converges much faster. The same `mean`/`std` are reused for validation and test data.

### 5.2 Weight initialisation
Weights are random (never all equal: identical neurons would receive identical gradients and stay identical),
biases start at 0.
```
heUniform      W ~ U(−√(6/n_in), +√(6/n_in))
heNormal       W ~ N(0, √(2/n_in))
xavierUniform  W ~ U(−√(6/(n_in+n_out)), +√(6/(n_in+n_out)))
```
The scale keeps the variance of the signal roughly constant from layer to layer.

### 5.3 The perceptron (one neuron)
```
z = Σ_k a_k · w_k + b          weighted sum of the previous layer's outputs, plus the bias
a = f(z)                        activation
```
Activations and their derivatives (needed by backpropagation):
```
sigmoid  f(z) = 1 / (1 + e^−z)        f'(z) = f(z)·(1 − f(z))
tanh     f(z) = tanh(z)               f'(z) = 1 − tanh²(z)
relu     f(z) = max(0, z)             f'(z) = 1 if z > 0 else 0
```

### 5.4 Feedforward (`MLP.forward`, `DenseLayer.forward`)
The whole batch goes through the network with matrix products:
```
for each layer l = 1 … L:
    Z[l] = A[l−1] · W[l] + b[l]            (m, n_out)
    A[l] = f(Z[l])                          hidden layers
A[L] = P = softmax(Z[L])                    output layer
softmax(z)_k = e^{z_k − max z} / Σ_j e^{z_j − max z}
```
Softmax turns the two output scores into a probability distribution (positive, summing to 1).
Subtracting `max z` does not change the result but prevents overflow in `exp`.
Every `Z[l]` and `A[l−1]` is kept in the layer, because backpropagation needs them.

### 5.5 Loss
Training minimises the **categorical cross-entropy**:
```
L = −1/m Σ_i Σ_k Y_ik · log P_ik
```
Evaluation uses the **binary cross-entropy** of the subject, with `p = P(M)` and `y = 1` for M:
```
E = −1/N Σ_n [ y_n log p_n + (1 − y_n) log(1 − p_n) ]
```
With two softmax outputs both formulas give the same value (checked by the tests).
Probabilities are clipped to `[1e−15, 1 − 1e−15]` so that `log(0)` never happens.
A confident wrong prediction costs a lot: `−log(0.01) ≈ 4.6`, while `−log(0.9) ≈ 0.1`.

### 5.6 Backpropagation (`MLP.backward`, `DenseLayer.backward`)
Backpropagation computes `∂L/∂W` and `∂L/∂b` for every layer with the **chain rule**, from the output back to the input.

**Output layer.** For softmax followed by cross-entropy the derivative of the loss with respect to `Z[L]` simplifies to
```
dZ[L] = (P − Y) / m
```
**Every layer, from the last to the first:**
```
dW[l]   = A[l−1]ᵀ · dZ[l]              (n_in, n_out), same shape as W[l]
db[l]   = Σ_rows dZ[l]                  (1, n_out)
dA[l−1] = dZ[l] · W[l]ᵀ                 the error sent to the previous layer
dZ[l−1] = dA[l−1] ⊙ f'(Z[l−1])          through the activation (⊙ = element-wise)
```
Why it works: `L` depends on `W[l]` only through `Z[l]`, and `∂Z[l]/∂W[l] = A[l−1]`, so
`∂L/∂W[l] = A[l−1]ᵀ · ∂L/∂Z[l]`; the error of a hidden neuron is the sum of the errors of the neurons it
feeds, weighted by the connecting weights, times the slope of its activation.

The tests compare these gradients with a numerical estimate `(L(w + ε) − L(w − ε)) / 2ε` for every weight
(relative error < 1e−6 for sigmoid, tanh and relu).

### 5.7 Gradient descent (`SGD.step`)
The gradient points towards increasing loss, so every parameter takes a small step the other way:
```
W[l] ← W[l] − learning_rate · dW[l]
b[l] ← b[l] − learning_rate · db[l]
```
**Mini-batch gradient descent:** each epoch shuffles the training set and cuts it into batches of
`batch_size`; one update is done per batch (456 / 8 = 57 updates per epoch). Small batches give
noisy but frequent steps, the whole set gives exact but rare steps.
- learning rate too large → the loss oscillates or diverges;
- learning rate too small → training is very slow.


#### How to read the gradient

For every weight, on every mini-batch:

1. Backpropagation computes the derivative `∂L/∂w`.
2. Look at its **sign**: it gives the direction.

| derivative `∂L/∂w` | what it means | what happens to the weight |
|---|---|---|
| positive | the weight grows → the loss grows | the weight **decreases** |
| negative | the weight grows → the loss falls | the weight **increases** |
| about 0 | the slope is flat | it hardly changes |

3. The step is `learning_rate × ∂L/∂w`, and it is subtracted: `w ← w − learning_rate · ∂L/∂w`.

The size or sign of the weight itself does not decide the direction, only the derivative does.
Example from a trained model: `w = −0.0022`, `∂L/∂w = −0.0821` (negative, so the weight increases):
`w' = −0.0022 − 0.0314 × (−0.0821) ≈ 0.0004`, and the loss on that example drops from 0.1103 to 0.0967.

### 5.8 One training step, all together
```
batch X, Y
  → Z1 = X·W1 + b1, A1 = f(Z1) → … → P = softmax(Z_L)     feedforward
  → L = cross-entropy(Y, P)                                loss
  → dZ_L = (P − Y)/m → dW, db for every layer              backpropagation
  → W ← W − lr·dW, b ← b − lr·db                           gradient descent
```

### 5.9 Overfitting
The model **overfits** when it learns the training set by heart (noise included) instead of the general
pattern: the training loss keeps decreasing while the validation loss stops improving and starts to rise.
The validation curve shows it. Remedies: fewer epochs or **early stopping**, a smaller network,
more data. With the default settings both curves go down together (final loss 0.048 / val_loss 0.087).

## 6. Bonuses

All five bonuses suggested by the subject are implemented and off by default:

| bonus | how to use | code |
|---|---|---|
| more complex optimizer: **Adam** | `--optimizer adam --learning_rate 0.001` | `mlp/optimizers/adam.py` |
| **several learning curves on the same graph** | `--compare run_a.csv run_b.csv` | `LearningCurves` |
| **history of the metrics** | every epoch is written to `training_history.csv` | `History` |
| **early stopping** | `--early_stopping 15` (restores the best weights) | `EarlyStopping` |
| **several metrics** | precision, recall, F1 per epoch; confusion matrix in predict | `Metrics` |

Extra: a step-by-step **web visualizer** that runs in Docker, a numerical gradient check, end-to-end tests.

**Adam** keeps a moving average of the gradient `m` and of its square `v`:
```
m ← β1·m + (1 − β1)·g         v ← β2·v + (1 − β2)·g²
m̂ = m / (1 − β1^t)            v̂ = v / (1 − β2^t)          (bias correction, both start at 0)
W ← W − lr · m̂ / (√v̂ + ε)     β1 = 0.9, β2 = 0.999, ε = 1e−8
```
Each weight gets its own effective step size.

```bash
python3 app/train_mlp.py --no_show --history run_sgd.csv
python3 app/train_mlp.py --optimizer adam --learning_rate 0.001 --no_show --history run_adam.csv
python3 app/train_mlp.py --early_stopping 15 --compare run_sgd.csv run_adam.csv
```

## 7. Visualizer (local or in Docker)

A web page that runs the pipeline with the project's own `mlp` package and **shows and explains every step**:

1. **Dataset**: statistics, first rows, class balance, how well each feature separates M and B, histogram of any feature by class.
2. **Split**: stratified train/validation split with your ratio and seed.
3. **Normalisation**: the spread of all features before/after, any feature before/after.
4. **Network**: drawing of the architecture; after training, the edges show the learned weights (red positive, blue negative, width = |w|).
5. **Training**: live loss and accuracy curves (training and validation), gradient size per layer, the console with the epoch lines, overfitting diagnosis. Every hyper-parameter is editable.
6. **Feedforward** on one validation example: the values of every layer as coloured cells, one neuron's weighted sum written out with real numbers, the softmax computation.
7. **Backpropagation**: `P − Y` at the output, the error of every layer going backwards, gradient norms, and one weight update `w − lr·∂L/∂w` with real numbers.
8. **Prediction**: binary cross-entropy (and the grade it gives on the evaluation scale), accuracy, precision/recall/F1, confusion matrix, distribution of `P(M)`, the examples that cost the most and the misclassified ones (click to open them in steps 6–7).

```bash
make visual                         # local, http://127.0.0.1:8042
make docker-visual                  # in a container, http://127.0.0.1:8042
# or by hand
docker build -t ft_mlp .
docker run --rm -it -p 8042:8000 ft_mlp
```

The programs and the tests also run in the container:

```bash
make docker-pipeline                # split + train (--no_show) + predict
make docker-test
docker run --rm ft_mlp python app/train_mlp.py --dataset data/data.csv --no_show --layer 32 16
```

| Feedforward and backpropagation | Prediction |
|---|---|
| ![feedforward](docs/screenshots/feedforward_backprop.png) | ![prediction](docs/screenshots/prediction.png) |

Full page: [docs/screenshots/visualizer_full.png](docs/screenshots/visualizer_full.png)

### Presentation mode (`/tour.html`)

An animated, step-by-step presentation of the whole algorithm, made for a defense or a talk.
Open **http://127.0.0.1:8042/tour.html** (or the "▶ Presentation" link of the explorer).
It trains the network if needed, picks one validation example and follows it through 20 slides:

| chapter | slides |
|---|---|
| Data | dataset, stratified split (`round(357 × 0.2) = 71` …) |
| Preprocessing | z-score with the real mean, std and value of the example |
| Network | parameter count, He/Xavier initialisation bound |
| Feedforward | one neuron's weighted sum, the activation, layer-by-layer matrices, **softmax** |
| Loss | categorical cross-entropy, the same value with the subject's binary cross-entropy, the −log p curve |
| Backpropagation | `P − Y` at the output, the gradient of one weight, the chain rule into the hidden layer |
| Gradient descent | `w ← w − η·∂L/∂w` with numbers, the loss before/after one step |
| Training | mini-batches and epochs, learning curves, Adam and early stopping |
| Prediction | saving the model, binary cross-entropy on the validation set, confusion matrix, summary |

Every formula appears in three stages: the general formula, then the **real numbers substituted**
into it, then the result. Every formula is linked to the lines of code that compute it: hovering it highlights them. Every slide has an animated drawing and an **"In the code"** card showing
the exact function that does the work (read live from the sources, e.g. `mlp/activations/softmax.py:8-10`),
with a link that opens the whole module.

Controls: `→` / space: next step, `←`: previous slide, `P`: autoplay, `F`: fullscreen, chapters in the top bar.
`tour.html#9` opens slide 9; `tour.html?slide=9&reveal=all` shows it fully revealed.

| Softmax | Backpropagation | Gradient descent |
|---|---|---|
| ![softmax](docs/screenshots/tour_softmax.png) | ![backprop](docs/screenshots/tour_backprop.png) | ![descent](docs/screenshots/tour_descent.png) |

### Presentation in 3D (`/tour3d.html`)

The same 20 slides, formulas and code cards, on top of a three.js scene of the **real trained network**
(every sphere is a neuron coloured by its activation on the example, every line a weight: red positive, blue negative).
The camera flies to the part of the network each slide talks about, and the scene acts it out:

- the 569 patients as a point cloud, split into training / validation, squeezed by the z-score, one example flying into the inputs;
- random weights flickering at initialisation;
- all 30 inputs travelling into one neuron (dot size = `a·w`), its activation leaving to the next layer;
- forward waves (blue) layer by layer, the output spheres growing to `P(B)` and `P(M)`, the target `Y` as a wireframe;
- the error `P − Y` flowing back (red), one weight's gradient, the chain rule into a hidden neuron;
- one gradient-descent step on a weight (it flips sign), batches and epochs, weights morphing from random to learned during the replayed training;
- the 113 validation examples running to their predicted output.

Layout: the source code on the left (the whole module, the current function lit up), the formulas in the middle,
the 3D scene on the right. **Every formula has its own animation**, which plays while that formula is the current step;
click a formula to replay it. **Hover a formula to highlight the exact lines of code that compute it** (the lines of
the current step are highlighted automatically). Drag to rotate, wheel to zoom, `C` hides the code.

| Weighted sum | Into the hidden layer | Gradient descent |
|---|---|---|
| ![neuron](docs/screenshots/tour3d_neuron.png) | ![backprop](docs/screenshots/tour3d_backprop.png) | ![descent](docs/screenshots/tour3d_descent.png) |

## 8. Tests

```bash
make test        # python3 tests/test_mlp.py && python3 tests/test_components.py
```
- `tests/test_mlp.py`: activations, softmax, losses, shapes, **numerical gradient check**, learning with SGD and Adam, save/load.
- `tests/test_components.py`: every class separately (initialisers, dense layer, losses, metrics, normaliser, MLP errors, SGD/Adam update rules, early stopping, history, trainer, dataset, stratified split) and **end-to-end runs of the three programs** (split → train → predict, wrong arguments, missing files).

## 9. Results

Defaults: `30 → 24 → 24 → 2`, sigmoid, heUniform, SGD, learning rate 0.0314, batch 8, 70 epochs, seed 42.

```
epoch 70/70 - loss: 0.0480 - val_loss: 0.0872 - acc: 0.9912 - val_acc: 0.9735
binary cross-entropy : 0.0872      accuracy : 0.9735 (110/113)
precision (M) 0.9535   recall (M) 0.9762   f1 0.9647
```

On 5 random 80/20 shuffles of the dataset (the procedure of `evaluation.py`), the binary cross-entropy on the
test part is between **0.056 and 0.094**.

## 10. Evaluation checklist

| item of the scale | where |
|---|---|
| at least 2 hidden layers by default, changeable | default `--layer 24 24`; `--layer 24 24 24`; fewer than 2 is refused |
| dataset split in train / validation | `app/split_data.py` (or `--dataset` in training) |
| softmax on the output layer | `Softmax` in `mlp/activations/softmax.py`, used by the last `DenseLayer` |
| metrics displayed at each epoch | `epoch xx/yy - loss - val_loss - acc - val_acc - …` |
| learning curves displayed at the end | loss and accuracy windows, training and validation (`learning_curves.png`) |
| metrics adapted to binary classification | cross-entropy, accuracy, precision, recall, F1 |
| the model learns, no overfitting | both losses decrease together (see the curves) |
| model saved: topology + weights | `saved_model.npz` |
| prediction loads model and dataset | `predict.py --model … --dataset …` |
| binary cross-entropy on the test set | printed by `predict.py` |

Evaluation run with the files of `evaluation.py`:
```bash
python3 evaluation.py                                    # -> data_training.csv, data_test.csv
python3 app/train_mlp.py --dataset data_training.csv     # splits it into train / validation itself
python3 app/predict.py --model saved_model.npz --dataset data_test.csv
```

## 11. Questions asked at the defense

- **Feedforward?** Compute the network's output: for each layer, weighted sum of the previous layer's outputs plus bias, then the activation; softmax at the end gives the probabilities. ([5.4](#54-feedforward-mlpforward-denselayerforward))
- **Backpropagation?** Compute how much every weight contributes to the loss with the chain rule, starting from `P − Y` at the output and passing the error backwards through `Wᵀ` and `f'`. ([5.6](#56-backpropagation-mlpbackward-denselayerbackward))
- **Gradient descent?** Update every weight against its gradient, `W ← W − lr·dW`, once per mini-batch, repeated for many epochs. ([5.7](#57-gradient-descent-sgdstep))
- **Overfitting?** The model memorises the training set: training loss down, validation loss up. Detected with the validation curve, prevented with early stopping. ([5.9](#59-overfitting))
- **Why a bias?** It shifts the activation threshold; without it every neuron's hyperplane would pass through the origin.
- **Why not zero weights?** All neurons of a layer would stay identical (same gradients): the symmetry never breaks.
- **Why normalise, and only with training statistics?** Features have scales from 0.001 to 1000; using validation/test statistics would leak information about data the model is not supposed to see.
- **Why softmax?** It outputs a probability distribution and, with cross-entropy, gives the simple gradient `P − Y`.
- **Why a validation set?** To measure the model on unseen data and detect overfitting.
