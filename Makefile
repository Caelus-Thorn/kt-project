.RECIPEPREFIX = >
PY ?= python

.PHONY: setup train eval test

setup:
> $(PY) -m pip install -r requirements.txt

train:
> $(PY) -m src.train

eval:
> $(PY) -m src.evaluate

test:
> $(PY) -m pytest -q