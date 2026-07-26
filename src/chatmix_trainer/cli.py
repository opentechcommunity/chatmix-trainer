"""Command-line interface for training chatbots."""

import argparse
import json
import sys
from pathlib import Path

from chatmix_trainer import TrainConfig, Trainer


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train a ChatMix chatbot from structured data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train from JSON file
  chatmix-train --input data.json --output bot.artifact

  # Train with custom config
  chatmix-train --input data.json --output bot.artifact --top-k 5 --threshold 0.4

  # Use different embedding model
  chatmix-train --input data.json --model all-MiniLM-L6-v2
        """,
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input JSON file with training data",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="chatbot.artifact",
        help="Output artifact file path (default: chatbot.artifact)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="BAAI/bge-small-en-v1.5",
        help="Embedding model name (default: BAAI/bge-small-en-v1.5)",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=3,
        help="Default top-k results (default: 3)",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=0.3,
        help="Minimum similarity threshold (default: 0.3)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Maximum chunk size in characters (default: 512, 0=no chunking)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show progress during training",
    )

    args = parser.parse_args()

    # Load training data
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(input_path) as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {args.input}: {e}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(data, list):
        print(f"Error: Input must be a JSON array, got {type(data).__name__}", file=sys.stderr)
        sys.exit(1)

    # Build config
    config = TrainConfig(
        embedding_model=args.model,
        top_k=args.top_k,
        similarity_threshold=args.threshold,
        chunk_size=args.chunk_size,
    )

    # Setup callbacks
    def on_progress(done: int, total: int) -> None:
        if args.verbose:
            pct = (done / total) * 100
            print(f"\rProcessing records: {done}/{total} ({pct:.1f}%)", end="", flush=True)

    def on_complete(result) -> None:  # type: ignore
        if args.verbose:
            print()  # New line after progress
        print(f"✓ Training complete!")
        print(f"  Records: {result.record_count}")
        print(f"  Model: {result.embedding_model}")
        print(f"  Duration: {result.elapsed_seconds:.2f}s")
        print(f"  Output: {result.artifact_path}")
        print(f"  Checksum: {result.checksum[:16]}...")

    # Train
    print(f"Training chatbot from {len(data)} records...")
    try:
        trainer = Trainer(config)
        result = trainer.train(
            data,
            output_path=args.output,
            on_complete=on_complete,
            on_progress=on_progress if args.verbose else None,
        )
    except Exception as e:
        print(f"\nError during training: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
