import argparse

from src.clustering.models import run_clustering
from Overbook.clustering.src.clustering.pipeline import run_preprocessing



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["preprocess", "cluster"])
    args = parser.parse_args()

    if args.command == "preprocess":
        run_preprocessing()
    elif args.command == "cluster":
        run_clustering()


if __name__ == "__main__":
    main()