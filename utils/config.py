import yaml
from pathlib import Path


class ConfigLoader:
    def __init__(self, config_path="configs/model_config.yaml"):
        self.config_path = Path(config_path)

    def load(self):
        with open(self.config_path, "r") as file:
            return yaml.safe_load(file)


config = ConfigLoader().load()