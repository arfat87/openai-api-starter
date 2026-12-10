"""Automated test suite for the OpenAI API Starter Project."""

import ast
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

PROJECT_DIR = Path(__file__).resolve().parent.parent


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_response(content: str = "Mock reply", finish_reason: str = "stop", model: str = "gpt-4o-mini"):
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=15, total_tokens=25),
    )


class TestFirstCall(unittest.TestCase):
    def test_missing_api_key_exits_cleanly(self):
        mod = load_module("first_call", "01_first_call.py")
        err = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                mod.make_first_call()
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("OPENAI_API_KEY", err.getvalue())

    def test_first_call_uses_modern_client_and_prints_tokens(self):
        mod = load_module("first_call", "01_first_call.py")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = make_response("A token is a chunk of text.")

        out = io.StringIO()
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}),
            patch.object(mod, "OpenAI", return_value=mock_client),
            redirect_stdout(out),
        ):
            result = mod.make_first_call(prompt="What is a token?", model="gpt-4o-mini")

        self.assertEqual(result, "A token is a chunk of text.")
        output = out.getvalue()
        self.assertIn("A token is a chunk of text.", output)
        self.assertIn("prompt: 10", output)
        self.assertIn("completion: 15", output)
        self.assertIn("total: 25", output)

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gpt-4o-mini")
        self.assertEqual(call_kwargs["messages"][0]["role"], "system")
        self.assertEqual(call_kwargs["messages"][1]["content"], "What is a token?")


class TestExperimentParameters(unittest.TestCase):
    def test_all_experiments_invoke_expected_parameters(self):
        mod = load_module("exp_params", "02_experiment_parameters.py")
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            make_response("Analogy"),
            make_response("CS definition"),
            make_response('{"concept": "recursion", "one_line_summary": "self-calling"}'),
            make_response("Truncated list...", finish_reason="length"),
            make_response("Full 5 tips list.", finish_reason="stop"),
            make_response("Brewed by bots."),
            make_response("Brewed by bots."),
            make_response("Beep boop espresso."),
            make_response("Cyber caffeine."),
            make_response("Quantum roast!"),
            make_response("Electric crema!"),
        ]

        out = io.StringIO()
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}),
            patch.object(mod, "OpenAI", return_value=mock_client),
            redirect_stdout(out),
        ):
            mod.main(["--experiment", "all"])

        self.assertEqual(mock_client.chat.completions.create.call_count, 11)
        output = out.getvalue()
        self.assertIn("EXPERIMENT 1: System Message", output)
        self.assertIn("finish_reason=length", output)
        self.assertIn("temperature=0.0", output)
        self.assertIn("temperature=1.3", output)

    def test_single_experiment_filter(self):
        mod = load_module("exp_params", "02_experiment_parameters.py")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = make_response("Output")

        out = io.StringIO()
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}),
            patch.object(mod, "OpenAI", return_value=mock_client),
            redirect_stdout(out),
        ):
            mod.main(["--experiment", "max_tokens"])

        self.assertEqual(mock_client.chat.completions.create.call_count, 2)


class TestInteractiveChat(unittest.TestCase):
    def test_interactive_commands_and_conversation_history(self):
        mod = load_module("chat_cli", "03_interactive_chat.py")
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            make_response("Hello there!"),
            make_response("You said hi earlier."),
        ]

        user_inputs = iter([
            "/temp 0.2",
            "/max-tokens 100",
            "Hi!",
            "What did I just say?",
            "/usage",
            "quit",
        ])

        out = io.StringIO()
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}),
            patch.object(mod, "OpenAI", return_value=mock_client),
            patch("builtins.input", side_effect=lambda _: next(user_inputs)),
            redirect_stdout(out),
        ):
            mod.main([])

        self.assertEqual(mock_client.chat.completions.create.call_count, 2)
        first_call = mock_client.chat.completions.create.call_args_list[0].kwargs
        second_call = mock_client.chat.completions.create.call_args_list[1].kwargs

        self.assertEqual(first_call["temperature"], 0.2)
        self.assertEqual(first_call["max_tokens"], 100)
        self.assertEqual(len(first_call["messages"]), 2)
        # Second call includes system + user1 + assistant1 + user2
        self.assertEqual(len(second_call["messages"]), 4)
        self.assertIn("total: 50", out.getvalue())

    def test_stateless_mode_does_not_accumulate_history(self):
        mod = load_module("chat_cli", "03_interactive_chat.py")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = make_response("Reply")

        user_inputs = iter(["First", "Second", "exit"])
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}),
            patch.object(mod, "OpenAI", return_value=mock_client),
            patch("builtins.input", side_effect=lambda _: next(user_inputs)),
            redirect_stdout(io.StringIO()),
        ):
            mod.main(["--stateless"])

        second_call = mock_client.chat.completions.create.call_args_list[1].kwargs
        self.assertEqual(len(second_call["messages"]), 2)


class TestCompareTemperatures(unittest.TestCase):
    def test_compare_temperatures_metrics_and_json_export(self):
        mod = load_module("compare_temps", "04_compare_temperatures.py")
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            make_response("The stars went dark at midnight."),
            make_response("The stars went dark at midnight."),
            make_response("Neon rain fell on orbital station nine."),
            make_response("A rogue satellite whispered my name."),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "report.json"
            out = io.StringIO()
            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}),
                patch.object(mod, "OpenAI", return_value=mock_client),
                redirect_stdout(out),
            ):
                mod.main([
                    "--temperatures", "0.0", "1.2",
                    "--runs", "2",
                    "--output-json", str(json_path),
                ])

            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data["results"]), 2)
            # temp 0.0 had identical outputs -> unique_outputs == 1
            self.assertEqual(data["results"][0]["unique_outputs"], 1)
            # temp 1.2 had distinct outputs -> unique_outputs == 2
            self.assertEqual(data["results"][1]["unique_outputs"], 2)
            self.assertGreater(
                data["results"][1]["unique_word_ratio"],
                data["results"][0]["unique_word_ratio"],
            )
            self.assertIn("SUMMARY TABLE", out.getvalue())


class TestJupyterNotebook(unittest.TestCase):
    def test_notebook_structure_and_python_cell_syntax(self):
        nb_path = PROJECT_DIR / "openai_api_walkthrough.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))

        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)

        full_code = ""
        for idx, cell in enumerate(code_cells):
            source = "".join(cell["source"])
            ast.parse(source, filename=f"cell_{idx}")
            full_code += source + "\n"

        # Ensure modern SDK syntax is used and legacy syntax is NOT called in code cells
        self.assertIn("from openai import OpenAI", full_code)
        self.assertIn("client.chat.completions.create", full_code)
        self.assertNotIn("openai.ChatCompletion.create", full_code)


if __name__ == "__main__":
    unittest.main()
