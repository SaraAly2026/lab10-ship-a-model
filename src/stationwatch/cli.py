import argparse
import json

from stationwatch import serve, stability, sweep
from stationwatch.config import load_config
from stationwatch.train import run_experiment


def main():
    parser = argparse.ArgumentParser(description="StationWatch command line interface")

    parser.add_argument(
        "command",
        choices=["train", "sweep", "stability", "serve"],
    )

    parser.add_argument("--config")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--model-type", choices=["logistic", "forest"])
    parser.add_argument("--logistic-c", type=float)
    parser.add_argument("--forest-n-estimators", type=int)
    parser.add_argument("--forest-max-depth", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--runs-dir")
    parser.add_argument("--registry-dir")

    args = parser.parse_args()

    if args.command == "train":
        overrides = {
            key: value
            for key, value in vars(args).items()
            if key not in ("command", "config") and value is not None
        }

        config = load_config(args.config, overrides)
        result = run_experiment(config)

        print(json.dumps(result, indent=4))

    elif args.command == "sweep":
        results = sweep.run_sweep()
        df = sweep.export_results(results)
        print(df.to_string(index=False))

    elif args.command == "stability":
        stability.run_stability()

    elif args.command == "serve":
        serve.main()


if __name__ == "__main__":
    main()
