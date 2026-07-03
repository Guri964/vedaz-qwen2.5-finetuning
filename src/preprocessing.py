import argparse
import json
import logging
import random
from pathlib import Path
from typing import List, Dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("VedazPreprocessor")


class VedazDatasetProcessor:
    def __init__(
        self,
        input_file: str,
        output_dir: str,
        train_ratio: float = 0.9,
        seed: int = 42,
    ):
        self.input_file = Path(input_file)
        self.output_dir = Path(output_dir)
        self.train_ratio = train_ratio
        self.seed = seed

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def parse_dataset(self) -> List[Dict]:
        """
        Robust parser for malformed JSON datasets containing
        consecutive JSON objects.
        """
        logger.info("Loading dataset...")

        raw = self.input_file.read_text(
            encoding="utf-8",
            errors="ignore",
        )

        raw = raw.replace("\ufeff", "").strip()

        decoder = json.JSONDecoder()

        examples = []
        idx = 0

        while idx < len(raw):

            while idx < len(raw) and raw[idx].isspace():
                idx += 1

            if idx >= len(raw):
                break

            try:
                obj, end = decoder.raw_decode(raw, idx)

                if isinstance(obj, dict):
                    if "messages" in obj:
                        examples.append(obj)

                idx = end

            except json.JSONDecodeError:
                idx += 1

        logger.info("Recovered %d conversations.", len(examples))

        return examples

    @staticmethod
    def remove_duplicates(examples: List[Dict]) -> List[Dict]:
        logger.info("Removing duplicate conversations...")

        unique = []
        seen = set()

        for example in examples:

            key = json.dumps(
                example["messages"],
                ensure_ascii=False,
                sort_keys=True,
            )

            if key not in seen:
                seen.add(key)
                unique.append(example)

        logger.info(
            "Unique conversations: %d",
            len(unique),
        )

        return unique

    def split_dataset(
        self,
        examples: List[Dict],
    ):

        logger.info("Splitting dataset...")

        random.seed(self.seed)
        random.shuffle(examples)

        split_idx = int(len(examples) * self.train_ratio)

        train = examples[:split_idx]
        validation = examples[split_idx:]

        logger.info(
            "Train: %d | Validation: %d",
            len(train),
            len(validation),
        )

        return train, validation

    def save_jsonl(
        self,
        data: List[Dict],
        output_file: Path,
    ):

        with output_file.open(
            "w",
            encoding="utf-8",
        ) as f:

            for sample in data:
                f.write(
                    json.dumps(
                        sample,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        logger.info("Saved -> %s", output_file)

    def run(self):

        logger.info("=" * 60)
        logger.info("Vedaz Dataset Preprocessing Started")
        logger.info("=" * 60)

        examples = self.parse_dataset()

        examples = self.remove_duplicates(examples)

        train, validation = self.split_dataset(examples)

        self.save_jsonl(
            train,
            self.output_dir / "train.jsonl",
        )

        self.save_jsonl(
            validation,
            self.output_dir / "validation.jsonl",
        )

        logger.info("=" * 60)
        logger.info("Dataset preprocessing completed successfully.")
        logger.info("=" * 60)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Vedaz Dataset Preprocessor"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to raw Vedaz dataset",
    )

    parser.add_argument(
        "--output_dir",
        default="dataset",
        help="Output directory",
    )

    parser.add_argument(
        "--train_ratio",
        default=0.9,
        type=float,
    )

    parser.add_argument(
        "--seed",
        default=42,
        type=int,
    )

    return parser.parse_args()


def main():

    args = parse_args()

    processor = VedazDatasetProcessor(
        input_file=args.input,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    processor.run()


if __name__ == "__main__":
    main()