# Multilayer Perceptron
# Targets rebuild only what is out of date: changing the dataset re-splits,
# changing the split or the model code retrains.

PYTHON  ?= python3
DATASET ?= data/data.csv
SEED    ?= 42
ARGS    ?=

TRAIN_CSV = data/data_train.csv
VALID_CSV = data/data_valid.csv
MODEL     = saved_model.npz

.PHONY: all install explore split train adam early compare predict test visual docker-build docker-visual docker-pipeline docker-test clean fclean re help \
	eval-split eval-train eval-predict eval

all: predict

install:
	$(PYTHON) -m pip install numpy pandas matplotlib

explore:
	$(PYTHON) app/prepare_data.py

MLP_SRC := $(wildcard mlp/*.py)

$(TRAIN_CSV): $(DATASET) app/split_data.py $(MLP_SRC)
	$(PYTHON) app/split_data.py --dataset $(DATASET) --seed $(SEED)

$(VALID_CSV): $(TRAIN_CSV)

split: $(TRAIN_CSV)

$(MODEL): $(TRAIN_CSV) $(VALID_CSV) app/train_mlp.py $(MLP_SRC)
	$(PYTHON) app/train_mlp.py --train $(TRAIN_CSV) --valid $(VALID_CSV) --seed $(SEED) --model $(MODEL) $(ARGS)

# `make train` always retrains (handy to try other hyper-parameters through ARGS)
train: $(TRAIN_CSV)
	$(PYTHON) app/train_mlp.py --train $(TRAIN_CSV) --valid $(VALID_CSV) --seed $(SEED) --model $(MODEL) $(ARGS)

# Bonus: Adam instead of SGD
adam: $(TRAIN_CSV)
	$(PYTHON) app/train_mlp.py --train $(TRAIN_CSV) --valid $(VALID_CSV) --seed $(SEED) --model $(MODEL) \
		--optimizer adam --learning_rate 0.001 --history run_adam.csv $(ARGS)

# Bonus: early stopping (restore best weights when val_loss stalls)
early: $(TRAIN_CSV)
	$(PYTHON) app/train_mlp.py --train $(TRAIN_CSV) --valid $(VALID_CSV) --seed $(SEED) --model $(MODEL) \
		--early_stopping 10 $(ARGS)

# Bonus: two runs (SGD + Adam), then one plot with both histories
compare: $(TRAIN_CSV)
	$(PYTHON) app/train_mlp.py --train $(TRAIN_CSV) --valid $(VALID_CSV) --seed $(SEED) --model $(MODEL) \
		--no_show --history run_sgd.csv
	$(PYTHON) app/train_mlp.py --train $(TRAIN_CSV) --valid $(VALID_CSV) --seed $(SEED) --model $(MODEL) \
		--optimizer adam --learning_rate 0.001 --no_show --history run_adam.csv
	$(PYTHON) app/train_mlp.py --train $(TRAIN_CSV) --valid $(VALID_CSV) --seed $(SEED) --model $(MODEL) \
		--compare run_sgd.csv run_adam.csv $(ARGS)

predict: $(MODEL)
	$(PYTHON) app/predict.py --model $(MODEL) --dataset $(VALID_CSV)

# Defense run. evaluation.py leaves data/data_training.csv and data/data_test.csv.
EVAL_TRAIN ?= data/data_training.csv
EVAL_TEST  ?= data/data_test.csv

eval-split:
	$(PYTHON) app/split_data.py --dataset $(EVAL_TRAIN) --seed $(SEED)

eval-train:
	$(PYTHON) app/train_mlp.py

eval-predict:
	$(PYTHON) app/predict.py --dataset $(EVAL_TEST)

eval: eval-split eval-train eval-predict

test:
	$(PYTHON) tests/test_mlp.py
	$(PYTHON) tests/test_components.py

# Step-by-step web visualizer on http://localhost:$(PORT)
PORT  ?= 8042
IMAGE ?= ft_mlp

visual:
	$(PYTHON) visualizer/server.py --port $(PORT)

docker-build:
	docker build -t $(IMAGE) .

docker-visual: docker-build
	docker run --rm -it -p $(PORT):8000 $(IMAGE)

docker-pipeline: docker-build
	docker run --rm $(IMAGE) sh -c "python app/split_data.py && python app/train_mlp.py --no_show $(ARGS) && python app/predict.py"

docker-test: docker-build
	docker run --rm $(IMAGE) sh -c "python tests/test_mlp.py && python tests/test_components.py"

clean:
	rm -rf __pycache__ mlp/__pycache__ app/__pycache__ tests/__pycache__ visualizer/__pycache__ .pytest_cache \
		learning_curves.png training_history.csv run_sgd.csv run_adam.csv

fclean: clean
	rm -f $(TRAIN_CSV) $(VALID_CSV) $(MODEL)

re: fclean all

help:
	@echo "make install   install numpy, pandas, matplotlib"
	@echo "make explore   print a quick analysis of the dataset"
	@echo "make split     data/data.csv -> data/data_train.csv + data/data_valid.csv"
	@echo "make train     train and save saved_model.npz   (ARGS='--layer 24 24 24 --epochs 84')"
	@echo "               bonus: ARGS='--optimizer adam --learning_rate 0.001 --early_stopping 15'"
	@echo "make adam      bonus: train with Adam (lr 0.001), history -> run_adam.csv"
	@echo "make early     bonus: train with early stopping (patience 10)"
	@echo "make compare   bonus: SGD + Adam histories on one learning-curves plot"
	@echo "make predict   evaluate the model on data/data_valid.csv"
	@echo "make eval-split    defense: split data/data_training.csv"
	@echo "make eval-train    defense: python3 app/train_mlp.py"
	@echo "make eval-predict  defense: predict on data/data_test.csv"
	@echo "make eval          those three, in order"
	@echo "make test      unit tests, gradient check, end-to-end tests"
	@echo "make visual   step-by-step web visualizer on http://127.0.0.1:8042  (PORT=... to change)"
	@echo "make docker-visual    same visualizer inside a Docker container"
	@echo "make docker-pipeline  split + train + predict inside the container"
	@echo "make docker-test      run the tests inside the container"
	@echo "make fclean    remove every generated file"
