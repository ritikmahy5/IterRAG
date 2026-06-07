.PHONY: install data indexes generate-plans train-planner train-fusion baseline parag test lint clean

install:
	pip install -r requirements.txt

data:
	bash scripts/download_data.sh

indexes:
	bash scripts/build_indexes.sh

generate-plans:
	python -c "from scripts.generate_plan_data import create_rule_based_plans; create_rule_based_plans('data/hotpotqa/hotpot_train_v1.1.json', 'data/plans/hotpotqa_train_plans.json')"

train-planner:
	python -m src.training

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
