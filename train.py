import argparse

import yaml

from core.load_plugins import load_plugins
from core.pipeline import train as run_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build model/preprocessor/dataset plugins and print a summary "
             "without running any training epochs.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.dry_run:
        plugins = load_plugins(cfg, include_datasets=False)
        model = plugins["model"].model
        print(f"dataset: {cfg['dataset']['name']}")
        print(f"model: {cfg['model']['name']}")
        print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"preprocessing: {cfg['preprocessing']['name']}")
        print("dry-run: plugins loaded and model constructed; no dataset access or training performed")
        return

    plugins = load_plugins(cfg)
    run_training(cfg, plugins)


if __name__ == "__main__":
    main()
