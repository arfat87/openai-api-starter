"""Step 3: Interactive CLI script that takes user input and returns model responses.

Supports live parameter adjustments via slash commands:
  /temp <float>       Change temperature (0.0 to 2.0)
  /max-tokens <int>   Change max_tokens (> 0)
  /system <text>      Update system message (resets conversation)
  /reset              Clear conversation history
  /usage              Show cumulative token usage for this session
  /help               Show available commands
  exit | quit         Exit the chat
"""

import argparse
import os
import sys
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

load_dotenv()

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive OpenAI Chat Completions CLI."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model name to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--system",
        default="You are a helpful, concise assistant.",
        help="System message controlling the assistant's behavior.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature between 0.0 and 2.0 (default: 0.7).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=300,
        help="Maximum tokens in each model response (default: 300).",
    )
    parser.add_argument(
        "--stateless",
        action="store_true",
        help="Do not keep prior turns in conversation history.",
    )
    return parser.parse_args(argv)


def handle_command(
    command: str,
    state: dict,
    messages: list[dict[str, str]],
) -> bool:
    """Process an interactive slash command. Returns True if handled."""
    if not command.startswith("/"):
        return False

    parts = command.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/help":
        print(
            "Commands:\n"
            "  /temp <0.0-2.0>     Update temperature\n"
            "  /max-tokens <int>   Update max_tokens\n"
            "  /system <text>      Set new system message and reset history\n"
            "  /reset              Clear conversation history\n"
            "  /usage              Show cumulative session token usage\n"
            "  exit | quit         Leave the chat\n"
        )
    elif cmd == "/temp":
        try:
            value = float(arg)
            if not 0.0 <= value <= 2.0:
                raise ValueError
            state["temperature"] = value
            print(f"Temperature set to {value}\n")
        except ValueError:
            print("Usage: /temp <number between 0.0 and 2.0>\n")
    elif cmd == "/max-tokens":
        try:
            value = int(arg)
            if value <= 0:
                raise ValueError
            state["max_tokens"] = value
            print(f"max_tokens set to {value}\n")
        except ValueError:
            print("Usage: /max-tokens <positive integer>\n")
    elif cmd == "/system":
        if not arg:
            print(f"Current system message: {state['system']}\n")
        else:
            state["system"] = arg
            messages[:] = [{"role": "system", "content": arg}]
            print("System message updated and conversation history reset.\n")
    elif cmd == "/reset":
        messages[:] = [{"role": "system", "content": state["system"]}]
        print("Conversation history cleared.\n")
    elif cmd == "/usage":
        print(
            f"Session tokens -> prompt: {state['prompt_tokens']}, "
            f"completion: {state['completion_tokens']}, "
            f"total: {state['total_tokens']}\n"
        )
    else:
        print(f"Unknown command '{cmd}'. Type /help for options.\n")

    return True


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if not os.getenv("OPENAI_API_KEY"):
        print(
            "Error: OPENAI_API_KEY is not set. Add it to your environment or .env file.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = OpenAI()
    state = {
        "model": args.model,
        "system": args.system,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "stateless": args.stateless,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    messages: list[dict[str, str]] = [{"role": "system", "content": state["system"]}]

    print(
        f"Chat started (model={state['model']}, temperature={state['temperature']}, "
        f"max_tokens={state['max_tokens']}, stateless={state['stateless']})"
    )
    print("Type /help for commands, or 'exit'/'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if handle_command(user_input, state, messages):
            continue

        request_messages = (
            [
                {"role": "system", "content": state["system"]},
                {"role": "user", "content": user_input},
            ]
            if state["stateless"]
            else [*messages, {"role": "user", "content": user_input}]
        )

        try:
            response = client.chat.completions.create(
                model=state["model"],
                messages=request_messages,
                temperature=state["temperature"],
                max_tokens=state["max_tokens"],
            )
        except AuthenticationError:
            print("Error: Invalid OpenAI API key. Check OPENAI_API_KEY.\n", file=sys.stderr)
            break
        except RateLimitError:
            print("Error: Rate limit or quota exceeded. Please wait and retry.\n", file=sys.stderr)
            continue
        except (APIConnectionError, APIError) as exc:
            print(f"Error calling OpenAI API: {exc}\n", file=sys.stderr)
            continue

        choice = response.choices[0]
        reply = (choice.message.content or "").strip()
        print(f"\nAssistant: {reply}")

        if response.usage:
            state["prompt_tokens"] += response.usage.prompt_tokens
            state["completion_tokens"] += response.usage.completion_tokens
            state["total_tokens"] += response.usage.total_tokens
            print(
                f"[finish={choice.finish_reason} | tokens: prompt={response.usage.prompt_tokens}, "
                f"completion={response.usage.completion_tokens}, "
                f"total={response.usage.total_tokens}]\n"
            )

        if not state["stateless"]:
            messages.append({"role": "user", "content": user_input})
            messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
