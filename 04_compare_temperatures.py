"""Step 4: Compare model outputs systematically across multiple temperature values."""

import argparse
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

load_dotenv()

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare OpenAI outputs across multiple temperature values."
    )
    parser.add_argument(
        "--prompt",
        default="Write a one-sentence opening line for a sci-fi mystery novel.",
        help="Prompt to test across all temperatures.",
    )
    parser.add_argument(
        "--system",
        default="You are a concise, imaginative writer.",
        help="System message for every call.",
    )
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[0.0, 0.5, 1.0, 1.4],
        help="Space-separated list of temperatures to compare (default: 0.0 0.5 1.0 1.4).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of samples per temperature (default: 3).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=80,
        help="Maximum tokens per completion (default: 80).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model name to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full comparison results as JSON.",
    )
    return parser.parse_args(argv)


def compare_temperatures(
    client: OpenAI,
    prompt: str,
    system: str,
    temperatures: list[float],
    runs: int = 3,
    max_tokens: int = 80,
    model: str = DEFAULT_MODEL,
) -> dict:
    """Run the same prompt multiple times per temperature and compute diversity stats."""
    results: list[dict] = []

    for temp in temperatures:
        samples: list[str] = []
        tokens_used = 0
        for _ in range(runs):
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=temp,
                max_tokens=max_tokens,
            )
            text = (response.choices[0].message.content or "").strip()
            samples.append(text)
            if response.usage:
                tokens_used += response.usage.total_tokens

        unique_outputs = len(set(samples))
        all_words = [w.lower().strip(".,!?;:\"'()[]{}") for s in samples for w in s.split()]
        unique_word_ratio = (
            round(len(set(all_words)) / len(all_words), 3) if all_words else 0.0
        )

        results.append(
            {
                "temperature": temp,
                "runs": runs,
                "unique_outputs": unique_outputs,
                "unique_word_ratio": unique_word_ratio,
                "total_tokens": tokens_used,
                "samples": samples,
            }
        )

    return {
        "model": model,
        "system": system,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "results": results,
    }


def print_report(report: dict) -> None:
    print(f"Model: {report['model']}")
    print(f"Prompt: {report['prompt']}")
    print("=" * 72)

    for entry in report["results"]:
        print(
            f"\nTemperature {entry['temperature']:.1f} "
            f"(unique outputs: {entry['unique_outputs']}/{entry['runs']}, "
            f"lexical diversity: {entry['unique_word_ratio']:.2f}, "
            f"tokens: {entry['total_tokens']})"
        )
        print("-" * 72)
        for idx, sample in enumerate(entry["samples"], start=1):
            print(f"  [{idx}] {sample}")

    print("\n" + "=" * 72)
    print("SUMMARY TABLE")
    print(f"{'Temperature':<14} {'Unique/Runs':<14} {'Lexical Div.':<15} {'Tokens':<10}")
    print("-" * 55)
    for entry in report["results"]:
        ratio = f"{entry['unique_outputs']}/{entry['runs']}"
        print(
            f"{entry['temperature']:<14.1f} {ratio:<14} "
            f"{entry['unique_word_ratio']:<15.2f} {entry['total_tokens']:<10}"
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if not os.getenv("OPENAI_API_KEY"):
        print(
            "Error: OPENAI_API_KEY is not set. Add it to your environment or .env file.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = OpenAI()
    try:
        report = compare_temperatures(
            client=client,
            prompt=args.prompt,
            system=args.system,
            temperatures=args.temperatures,
            runs=args.runs,
            max_tokens=args.max_tokens,
            model=args.model,
        )
    except AuthenticationError:
        print("Error: Invalid OpenAI API key. Check OPENAI_API_KEY.", file=sys.stderr)
        sys.exit(1)
    except RateLimitError:
        print("Error: OpenAI rate limit or quota exceeded.", file=sys.stderr)
        sys.exit(1)
    except (APIConnectionError, APIError) as exc:
        print(f"Error calling OpenAI API: {exc}", file=sys.stderr)
        sys.exit(1)

    print_report(report)

    if args.output_json:
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
