"""Step 2: Experiment with system messages, max_tokens, and temperature."""

import argparse
import os
import sys
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

load_dotenv()

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment with system messages, max_tokens, and temperature."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model name to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--experiment",
        choices=["all", "system", "max_tokens", "temperature"],
        default="all",
        help="Which experiment to run (default: all).",
    )
    return parser.parse_args(argv)


def get_client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        print(
            "Error: OPENAI_API_KEY is not set. Add it to your environment or .env file.",
            file=sys.stderr,
        )
        sys.exit(1)
    return OpenAI()


def experiment_system_messages(client: OpenAI, model: str = DEFAULT_MODEL) -> None:
    """Show how changing the system message changes the model's behavior."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: System Message (Controlling Persona & Format)")
    print("=" * 70)

    user_prompt = "Explain recursion."
    system_prompts = [
        (
            "Beginner-friendly tutor",
            "Explain concepts using a short everyday analogy for a 10-year-old.",
        ),
        (
            "Strict technical reference",
            "Respond with a concise computer science definition in 2 bullet points.",
        ),
        (
            "JSON-only API",
            'Return ONLY valid JSON with keys "concept" and "one_line_summary".',
        ),
    ]

    for label, system_msg in system_prompts:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=120,
        )
        print(f"\n[{label}]")
        print((response.choices[0].message.content or "").strip())


def experiment_max_tokens(client: OpenAI, model: str = DEFAULT_MODEL) -> None:
    """Show how max_tokens caps output length and affects finish_reason."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: max_tokens (Controlling Response Length)")
    print("=" * 70)

    user_prompt = "List 5 tips for writing clean Python code with a brief explanation for each."

    for limit in (25, 150):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a senior Python engineer."},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=limit,
        )
        choice = response.choices[0]
        usage = response.usage
        comp_tokens = usage.completion_tokens if usage else "n/a"
        print(
            f"\n[max_tokens={limit} | completion_tokens={comp_tokens} "
            f"| finish_reason={choice.finish_reason}]"
        )
        print((choice.message.content or "").strip())


def experiment_temperature(client: OpenAI, model: str = DEFAULT_MODEL) -> None:
    """Compare outputs at different temperature values on the same creative prompt."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: temperature (Deterministic vs. Creative Outputs)")
    print("=" * 70)

    user_prompt = "Invent a one-sentence tagline for a coffee shop run by robots."
    temperatures = [0.0, 0.7, 1.3]

    for temp in temperatures:
        print(f"\n[temperature={temp}]")
        # Run 2 samples per temperature so you can see consistency vs. variation
        for run in range(1, 3):
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a creative copywriter."},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temp,
                max_tokens=60,
            )
            text = (response.choices[0].message.content or "").strip()
            print(f"  Sample {run}: {text}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    client = get_client()

    try:
        if args.experiment in ("all", "system"):
            experiment_system_messages(client, model=args.model)
        if args.experiment in ("all", "max_tokens"):
            experiment_max_tokens(client, model=args.model)
        if args.experiment in ("all", "temperature"):
            experiment_temperature(client, model=args.model)
    except AuthenticationError:
        print("Error: Invalid OpenAI API key. Check OPENAI_API_KEY.", file=sys.stderr)
        sys.exit(1)
    except RateLimitError:
        print("Error: OpenAI rate limit or quota exceeded.", file=sys.stderr)
        sys.exit(1)
    except APIConnectionError as exc:
        print(f"Error: Could not connect to OpenAI API: {exc}", file=sys.stderr)
        sys.exit(1)
    except APIError as exc:
        print(f"Error: OpenAI API returned an error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
