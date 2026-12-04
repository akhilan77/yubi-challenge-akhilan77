IMAGE ?= yubi-bond-engine
PY ?= python

.PHONY: run serve docker-serve install test test-all bench demo

## One command: build the image (runs the test suite) and run end-to-end on sample data
run:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE)

## API + web UI on http://localhost:8000
docker-serve:
	docker build -t $(IMAGE) . && docker run --rm -p 8000:8000 $(IMAGE) serve

## Local (no Docker)
install:
	$(PY) -m pip install --require-hashes --no-deps -r requirements.lock

demo:
	PYTHONPATH=src $(PY) -m bondengine demo

serve:
	PYTHONPATH=src $(PY) -m bondengine serve

test:
	$(PY) -m pytest -q -m "not slow"

test-all:
	$(PY) -m pytest -q --hypothesis-profile=thorough

bench:
	PYTHONPATH=src $(PY) -m bondengine bench
