"""Score flat/nested JSON field predictions with the extracted generic metrics."""
import argparse
import json
from scripts.kie_metrics import aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()
    with open(args.predictions, encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or any("ground_truth" not in row for row in rows):
        parser.error("Every prediction must have ground_truth; empty files are not scored")
    print(json.dumps(aggregate(
        [row["prediction"] for row in rows],
        [row["ground_truth"] for row in rows], strict=True,
    ), indent=2))


if __name__ == "__main__":
    main()
