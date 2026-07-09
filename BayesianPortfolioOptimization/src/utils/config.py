from pathlib import Path
import yaml


class Config:

    def __init__(self):

        config_file = Path("config/settings.yaml")

        with open(config_file) as f:

            self.config = yaml.safe_load(f)

    def get(self, *keys):

        value = self.config

        for key in keys:

            value = value[key]

        return value
if __name__ == "__main__":
    
    cfg = Config()

    print(cfg.get("project", "name"))
    print(cfg.get("data", "period"))
    print(cfg.get("portfolio", "risk_free_rate"))