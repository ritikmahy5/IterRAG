.PHONY: install data indexes train-planner train-fusion baseline parag test lint clean

install:
	pip install -r requirements.txt

data:
	bash scripts/download_data.sh

indexes:
	bash scripts/build_indexes.sh

train-planner:
	python -m src.training.planner_trainer model=planner_t5 data=hotpotqa

train-fusion:
	python -m src.training.fusion_trainer model=fusion_mlp data=hotpotqa

baseline:
	python -m src.pipeline.orchestrator experiment=baseline

parag:
	python -m src.pipeline.orchestrator experiment=parag

test:
	pytest tests/ -v --cov=src

lint:
	ruff check src/ tests/

clean:
	rm -rf indexes/ logs/ outputs/ wandb/ __pycache__ */__pycache__ **/__pycache__
