.PHONY: setup train evaluate test clean

setup:
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt
	python -m pip install -e .

train:
	PYTHONPATH=src python -m spotify_success.train --config configs/train.yaml

evaluate:
	PYTHONPATH=src python -m spotify_success.evaluate --metrics reports/metrics.json

test:
	pytest -q

clean:
	rm -rf data/raw reports/figures/*.png reports/metrics.json reports/models
