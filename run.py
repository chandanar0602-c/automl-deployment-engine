import argparse
import pandas as pd
from src.data.validation import validate_dataset
from src.data.preprocessing import preprocess_data
from src.automl.trainer import train_models


def main():
    parser = argparse.ArgumentParser(description="Train AutoML models from a CSV file.")
    parser.add_argument("csv_path")
    parser.add_argument("--target", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    print("Validation:", validate_dataset(df))
    data = preprocess_data(df, args.target)
    result = train_models(data)
    print("Task:", result["task"])
    print("Best model:", result["best_model"])
    print("Results:", result["results"])


if __name__ == "__main__":
    main()
