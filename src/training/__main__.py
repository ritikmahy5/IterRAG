import logging
from pathlib import Path

from src.training.planner_trainer import train_planner

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    train_planner()
