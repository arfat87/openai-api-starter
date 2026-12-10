"""Step 1: Make your first API call using the modern OpenAI Python SDK (>= 1.0.0)."""

import argparse
import os
import sys
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

# Load environment variables from a local .env file (if present)
load_dotenv()

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Make a single Chat Completions API call and inspect token usage."
    )
    parser.add_argument(
        "--prompt",
        default="Explain what an API token is in two simple sentences.",
        help="User prompt to send to the model.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model name to use (default: {DEFAULT_MODEL}).",
    )
    return parser.parse_args(argv)


def make_first_call(
    prompt: str = "Explain what an API token is in two simple sentences.",
    model: str = DEFAULT_MODEL,
) -> str:
    if not os.getenv("OPENAI_API_KEY"):
        print(
            "Error: OPENAI_API_KEY is not set. Add it to your environment or .env file.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Modern SDK syntax (>= 1.0.0): reads OPENAI_API_KEY automatically from the environment
    client = OpenAI()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a clear, concise programming tutor."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=150,
        )
    except AuthenticationError:
        print("Error: Invalid OpenAI API key. Check OPENAI_API_KEY.", file=sys.stderr)
        sys.exit(1)
    except RateLimitError:
        print("Error: OpenAI rate limit or quota exceeded. Check your billing/usage.", file=sys.stderr)
        sys.exit(1)
    except APIConnectionError as exc:
        print(f"Error: Could not connect to OpenAI API: {exc}", file=sys.stderr)
        sys.exit(1)
    except APIError as exc:
        print(f"Error: OpenAI API returned an error: {exc}", file=sys.stderr)
        sys.exit(1)

    choice = response.choices[0]
    message = (choice.message.content or "").strip()
    usage = response.usage

    print(f"Model: {response.model} | Finish reason: {choice.finish_reason}")
    print("-" * 60)
    print(message)
    print("-" * 60)
    if usage:
        print(
            f"Tokens used -> prompt: {usage.prompt_tokens}, "
            f"completion: {usage.completion_tokens}, "
            f"total: {usage.total_tokens}"
        )
    return message


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    make_first_call(prompt=args.prompt, model=args.model)


if __name__ == "__main__":
    main()
