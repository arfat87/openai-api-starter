"""Interactive Web Playground for the OpenAI Python API Starter Project.

Uses the modern OpenAI Python SDK (>= 1.0.0) when OPENAI_API_KEY is configured,
and provides a clearly badged Demo Mode fallback when no API key is set so the
entire UI can be explored and tested locally.
"""

import json
import os
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
PORT = int(os.getenv("PORT", "8080"))


def has_api_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def approx_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))


def demo_completion(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
) -> dict:
    """Simulated response mirroring OpenAI Chat Completions when OPENAI_API_KEY is unset."""
    system_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
    user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    lower_sys = system_msg.lower()
    lower_user = user_msg.lower()

    if "json" in lower_sys:
        text = json.dumps(
            {
                "concept": "recursion",
                "one_line_summary": "A function that solves a problem by calling itself on smaller inputs until a base case is reached.",
            }
        )
    elif "10-year-old" in lower_sys or "analogy" in lower_sys:
        text = (
            "Recursion is like opening a set of Russian nesting dolls: each doll holds a smaller doll "
            "inside until you reach the tiniest solid doll at the center (the base case)."
        )
    elif "2 bullet" in lower_sys or "computer science" in lower_sys:
        text = (
            "- A self-referential function definition where a problem is reduced into smaller instances of itself.\n"
            "- Requires a terminating base case to prevent infinite call-stack growth."
        )
    elif "tagline" in lower_user or "coffee" in lower_user:
        low_pool = ["Precision-brewed espresso, engineered by robots for humans."]
        mid_pool = [
            "Precision-brewed espresso, engineered by robots for humans.",
            "Freshly compiled caffeine, poured to perfection by friendly bots.",
            "Where warm hospitality meets robotic barista precision.",
        ]
        high_pool = [
            "Quantum-steamed lattes crafted by caffeinated androids at light speed!",
            "Beep, grind, bloom: cybernetic crema for curious minds.",
            "Zero-latency espresso brewed by titanium hands with electric soul.",
            "Circuit-roasted beans and neon foam, poured fresh every millisecond.",
        ]
        if temperature <= 0.15:
            text = low_pool[0]
        elif temperature <= 0.85:
            text = random.choice(mid_pool)
        else:
            text = random.choice(high_pool)
    elif "opening line" in lower_user or "sci-fi" in lower_user:
        low_pool = ["The orbital lighthouse went dark three minutes before the station's clocks began running backward."]
        mid_pool = [
            "The orbital lighthouse went dark three minutes before the station's clocks began running backward.",
            "Inspector Vance knew the distress beacon was fake because the ship sending it had been scrapped a decade ago.",
            "Every passenger on Deck 9 remembered boarding the starliner, yet the manifest listed only empty cabins.",
        ]
        high_pool = [
            "A porcelain satellite whispered my childhood nickname across an encrypted nebula channel.",
            "Rain fell upward inside Dome Seven the morning the chief archivist vanished into a hologram.",
            "The android detective smelled ozone, burnt cinnamon, and an alibi forged two galaxies away.",
            "When Europa's ice cracked in Morse code, nobody expected it to spell the captain's secret password.",
        ]
        if temperature <= 0.15:
            text = low_pool[0]
        elif temperature <= 0.85:
            text = random.choice(mid_pool)
        else:
            text = random.choice(high_pool)
    elif "clean python" in lower_user or "5 tips" in lower_user:
        text = (
            "1. Use descriptive variable and function names that reveal intent.\n"
            "2. Keep functions short and focused on a single responsibility.\n"
            "3. Add type hints and concise docstrings for public interfaces.\n"
            "4. Handle errors explicitly instead of using bare except blocks.\n"
            "5. Write automated tests and format code consistently with PEP 8."
        )
    else:
        text = (
            f"Demo response for '{user_msg[:80]}': An LLM breaks text into tokens (~3/4 of a word each), "
            f"follows your system instructions, and samples the next token using temperature={temperature}."
        )

    words = text.split()
    max_words = max(4, int(max_tokens / 1.35))
    finish_reason = "stop"
    if len(words) > max_words:
        text = " ".join(words[:max_words]) + "..."
        finish_reason = "length"

    prompt_tokens = sum(approx_tokens(m["content"]) for m in messages) + 8
    completion_tokens = min(max_tokens, approx_tokens(text))

    return {
        "mode": "demo",
        "model": model,
        "content": text,
        "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def call_model(
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 150,
) -> dict:
    if not has_api_key():
        return demo_completion(messages, model, temperature, max_tokens)

    client = OpenAI()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    choice = response.choices[0]
    usage = response.usage
    return {
        "mode": "live",
        "model": response.model,
        "content": (choice.message.content or "").strip(),
        "finish_reason": choice.finish_reason,
        "usage": {
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "total_tokens": usage.total_tokens if usage else 0,
        },
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>OpenAI Python API Starter Playground</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-2: #0b1220;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --green: #10b981;
      --amber: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      border-bottom: 1px solid var(--border);
      background: #0b1220;
      padding: 18px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    header h1 { margin: 0; font-size: 1.25rem; }
    header p { margin: 2px 0 0; color: var(--muted); font-size: 0.9rem; }
    .badge {
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      border: 1px solid var(--border);
    }
    .badge.live { background: rgba(16, 185, 129, 0.15); color: #34d399; border-color: #059669; }
    .badge.demo { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border-color: #d97706; }
    .container { max-width: 1040px; margin: 24px auto; padding: 0 20px 48px; }
    .tabs {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
    }
    .tab-btn {
      background: var(--panel);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 9px 16px;
      border-radius: 8px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.9rem;
    }
    .tab-btn.active {
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
    }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 16px;
    }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
    input[type="text"], input[type="number"], select, textarea {
      width: 100%;
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      font-size: 0.92rem;
      font-family: inherit;
    }
    textarea { resize: vertical; min-height: 80px; }
    input[type="range"] { width: 100%; accent-color: var(--accent); }
    button.primary {
      background: var(--accent);
      color: #fff;
      border: none;
      padding: 10px 18px;
      border-radius: 8px;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.92rem;
    }
    button.primary:hover { background: var(--accent-hover); }
    button.secondary {
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
      padding: 9px 14px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.88rem;
    }
    .output-box {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      white-space: pre-wrap;
      font-size: 0.93rem;
      margin-top: 12px;
    }
    .meta-bar {
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      margin-top: 10px;
      font-size: 0.82rem;
      color: var(--muted);
    }
    .meta-pill {
      background: var(--panel-2);
      border: 1px solid var(--border);
      padding: 4px 10px;
      border-radius: 6px;
    }
    .chat-log {
      max-height: 320px;
      overflow-y: auto;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      margin-bottom: 14px;
    }
    .chat-msg { margin-bottom: 12px; padding: 10px 12px; border-radius: 8px; }
    .chat-msg.user { background: rgba(99, 102, 241, 0.2); border: 1px solid rgba(99, 102, 241, 0.4); }
    .chat-msg.assistant { background: #162033; border: 1px solid var(--border); }
    .chat-role { font-size: 0.75rem; text-transform: uppercase; color: var(--muted); font-weight: 700; margin-bottom: 4px; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.9rem; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); }
    .row-actions { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 14px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>OpenAI Python API Starter Playground</h1>
      <p>Modern SDK (<code>openai &gt;= 1.0.0</code>) — First Call, Parameters, Interactive Chat &amp; Temperature Comparison</p>
    </div>
    <span id="mode-badge" class="badge demo">Checking mode...</span>
  </header>

  <div class="container">
    <div class="tabs" role="tablist">
      <button class="tab-btn active" data-tab="tab-first">1. First API Call</button>
      <button class="tab-btn" data-tab="tab-experiments">2. Parameter Experiments</button>
      <button class="tab-btn" data-tab="tab-chat">3. Interactive Chat</button>
      <button class="tab-btn" data-tab="tab-temps">4. Temperature Comparison</button>
    </div>

    <!-- TAB 1: FIRST CALL -->
    <section id="tab-first" class="tab-panel active">
      <div class="card">
        <h2 style="margin-top:0">Make Your First API Call</h2>
        <div class="grid-2">
          <div>
            <label for="fc-model">Model</label>
            <input id="fc-model" type="text" value="gpt-4o-mini" />
          </div>
          <div>
            <label for="fc-max-tokens">max_tokens</label>
            <input id="fc-max-tokens" type="number" value="150" min="10" max="2000" />
          </div>
        </div>
        <div style="margin-top:12px">
          <label for="fc-temp">temperature: <span id="fc-temp-val">0.7</span></label>
          <input id="fc-temp" type="range" min="0" max="2" step="0.1" value="0.7" />
        </div>
        <div style="margin-top:12px">
          <label for="fc-system">System Message</label>
          <input id="fc-system" type="text" value="You are a clear, concise programming tutor." />
        </div>
        <div style="margin-top:12px">
          <label for="fc-prompt">User Prompt</label>
          <textarea id="fc-prompt">Explain what an API token is in two simple sentences.</textarea>
        </div>
        <div class="row-actions">
          <button id="fc-run" class="primary">Send API Call</button>
        </div>
        <div id="fc-result" class="output-box" style="display:none"></div>
        <div id="fc-meta" class="meta-bar"></div>
      </div>
    </section>

    <!-- TAB 2: EXPERIMENTS -->
    <section id="tab-experiments" class="tab-panel">
      <div class="card">
        <h2 style="margin-top:0">Parameter Experiments</h2>
        <p style="color:var(--muted);margin-top:0">Run the three core experiments from <code>02_experiment_parameters.py</code> side by side.</p>
        <div class="row-actions">
          <button class="primary" id="exp-system">Run System Message Experiment</button>
          <button class="primary" id="exp-max">Run max_tokens Experiment</button>
          <button class="primary" id="exp-temp">Run Temperature Experiment</button>
        </div>
        <div id="exp-output" style="margin-top:16px"></div>
      </div>
    </section>

    <!-- TAB 3: INTERACTIVE CHAT -->
    <section id="tab-chat" class="tab-panel">
      <div class="card">
        <h2 style="margin-top:0">Interactive Chat</h2>
        <div class="grid-2" style="margin-bottom:12px">
          <div>
            <label for="chat-system">System Message</label>
            <input id="chat-system" type="text" value="You are a helpful, concise assistant." />
          </div>
          <div>
            <label for="chat-temp">temperature: <span id="chat-temp-val">0.7</span></label>
            <input id="chat-temp" type="range" min="0" max="2" step="0.1" value="0.7" />
          </div>
        </div>
        <div id="chat-log" class="chat-log">
          <div style="color:var(--muted);font-size:0.9rem">No messages yet. Type a prompt below to start chatting.</div>
        </div>
        <div class="grid-2">
          <input id="chat-input" type="text" placeholder="Ask anything..." />
          <div style="display:flex;gap:8px;align-items:center">
            <button id="chat-send" class="primary">Send</button>
            <button id="chat-reset" class="secondary">Reset</button>
            <span id="chat-tokens" class="meta-pill">Session tokens: 0</span>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 4: TEMPERATURE COMPARISON -->
    <section id="tab-temps" class="tab-panel">
      <div class="card">
        <h2 style="margin-top:0">Temperature Comparison</h2>
        <div style="margin-bottom:12px">
          <label for="tc-prompt">Prompt</label>
          <textarea id="tc-prompt">Write a one-sentence opening line for a sci-fi mystery novel.</textarea>
        </div>
        <div class="grid-2">
          <div>
            <label for="tc-temps">Temperatures (comma-separated)</label>
            <input id="tc-temps" type="text" value="0.0, 0.5, 1.0, 1.4" />
          </div>
          <div>
            <label for="tc-runs">Runs per temperature</label>
            <input id="tc-runs" type="number" value="3" min="1" max="5" />
          </div>
        </div>
        <div class="row-actions">
          <button id="tc-run" class="primary">Compare Temperatures</button>
        </div>
        <div id="tc-output" style="margin-top:16px"></div>
      </div>
    </section>
  </div>

  <script>
    async function postJSON(url, body) {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      return res.json();
    }

    // Status badge
    fetch("/api/status").then(r => r.json()).then(data => {
      const badge = document.getElementById("mode-badge");
      if (data.live) {
        badge.textContent = `Live OpenAI API (${data.default_model})`;
        badge.className = "badge live";
      } else {
        badge.textContent = `Demo Mode — Set OPENAI_API_KEY for live calls`;
        badge.className = "badge demo";
      }
      document.getElementById("fc-model").value = data.default_model;
    });

    // Tabs
    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(btn.dataset.tab).classList.add("active");
      });
    });

    // Sliders
    document.getElementById("fc-temp").addEventListener("input", e => {
      document.getElementById("fc-temp-val").textContent = e.target.value;
    });
    document.getElementById("chat-temp").addEventListener("input", e => {
      document.getElementById("chat-temp-val").textContent = e.target.value;
    });

    // Tab 1: First Call
    document.getElementById("fc-run").addEventListener("click", async () => {
      const resBox = document.getElementById("fc-result");
      const metaBox = document.getElementById("fc-meta");
      resBox.style.display = "block";
      resBox.textContent = "Calling model...";
      metaBox.innerHTML = "";
      const data = await postJSON("/api/chat", {
        model: document.getElementById("fc-model").value,
        temperature: parseFloat(document.getElementById("fc-temp").value),
        max_tokens: parseInt(document.getElementById("fc-max-tokens").value, 10),
        messages: [
          { role: "system", content: document.getElementById("fc-system").value },
          { role: "user", content: document.getElementById("fc-prompt").value },
        ],
      });
      resBox.textContent = data.content || data.error;
      if (data.usage) {
        metaBox.innerHTML = `
          <span class="meta-pill">mode: ${data.mode}</span>
          <span class="meta-pill">model: ${data.model}</span>
          <span class="meta-pill">finish_reason: ${data.finish_reason}</span>
          <span class="meta-pill">prompt_tokens: ${data.usage.prompt_tokens}</span>
          <span class="meta-pill">completion_tokens: ${data.usage.completion_tokens}</span>
          <span class="meta-pill">total_tokens: ${data.usage.total_tokens}</span>
        `;
      }
    });

    // Tab 2: Experiments
    async function runExperiment(kind) {
      const container = document.getElementById("exp-output");
      container.innerHTML = '<div class="output-box">Running experiment...</div>';
      const data = await postJSON("/api/experiment", { kind });
      container.innerHTML = data.items.map(item => `
        <div class="card" style="background:var(--panel-2)">
          <strong>${item.label}</strong>
          <div class="meta-bar" style="margin-top:6px">
            <span class="meta-pill">finish_reason: ${item.finish_reason}</span>
            <span class="meta-pill">tokens: ${item.usage.total_tokens}</span>
          </div>
          <div class="output-box" style="margin-top:8px">${item.content}</div>
        </div>
      `).join("");
    }
    document.getElementById("exp-system").addEventListener("click", () => runExperiment("system"));
    document.getElementById("exp-max").addEventListener("click", () => runExperiment("max_tokens"));
    document.getElementById("exp-temp").addEventListener("click", () => runExperiment("temperature"));

    // Tab 3: Chat
    let chatHistory = [];
    let sessionTokens = 0;

    function renderChat() {
      const log = document.getElementById("chat-log");
      if (!chatHistory.length) {
        log.innerHTML = '<div style="color:var(--muted);font-size:0.9rem">No messages yet. Type a prompt below to start chatting.</div>';
        return;
      }
      log.innerHTML = chatHistory.map(m => `
        <div class="chat-msg ${m.role}">
          <div class="chat-role">${m.role}</div>
          <div>${m.content}</div>
        </div>
      `).join("");
      log.scrollTop = log.scrollHeight;
    }

    async function sendChat() {
      const input = document.getElementById("chat-input");
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      chatHistory.push({ role: "user", content: text });
      renderChat();

      const messages = [
        { role: "system", content: document.getElementById("chat-system").value },
        ...chatHistory,
      ];
      const data = await postJSON("/api/chat", {
        messages,
        temperature: parseFloat(document.getElementById("chat-temp").value),
        max_tokens: 200,
      });
      chatHistory.push({ role: "assistant", content: data.content || data.error });
      if (data.usage) {
        sessionTokens += data.usage.total_tokens;
        document.getElementById("chat-tokens").textContent = `Session tokens: ${sessionTokens}`;
      }
      renderChat();
    }
    document.getElementById("chat-send").addEventListener("click", sendChat);
    document.getElementById("chat-input").addEventListener("keydown", e => {
      if (e.key === "Enter") sendChat();
    });
    document.getElementById("chat-reset").addEventListener("click", () => {
      chatHistory = [];
      sessionTokens = 0;
      document.getElementById("chat-tokens").textContent = "Session tokens: 0";
      renderChat();
    });

    // Tab 4: Temperature Comparison
    document.getElementById("tc-run").addEventListener("click", async () => {
      const out = document.getElementById("tc-output");
      out.innerHTML = '<div class="output-box">Comparing temperatures...</div>';
      const temps = document.getElementById("tc-temps").value
        .split(",")
        .map(s => parseFloat(s.trim()))
        .filter(n => !Number.isNaN(n));
      const runs = parseInt(document.getElementById("tc-runs").value, 10) || 3;
      const data = await postJSON("/api/compare-temperatures", {
        prompt: document.getElementById("tc-prompt").value,
        temperatures: temps,
        runs,
      });

      const tableRows = data.results.map(r => `
        <tr>
          <td><strong>${r.temperature.toFixed(1)}</strong></td>
          <td>${r.unique_outputs} / ${r.runs}</td>
          <td>${r.unique_word_ratio.toFixed(2)}</td>
          <td>${r.total_tokens}</td>
        </tr>
      `).join("");

      const detailCards = data.results.map(r => `
        <div class="card" style="background:var(--panel-2)">
          <strong>Temperature ${r.temperature.toFixed(1)}</strong>
          <ol style="margin:8px 0 0;padding-left:20px">
            ${r.samples.map(s => `<li style="margin-bottom:6px">${s}</li>`).join("")}
          </ol>
        </div>
      `).join("");

      out.innerHTML = `
        <table>
          <thead><tr><th>Temperature</th><th>Unique / Runs</th><th>Lexical Diversity</th><th>Total Tokens</th></tr></thead>
          <tbody>${tableRows}</tbody>
        </table>
        <div style="margin-top:14px">${detailCards}</div>
      `;
    });
  </script>
</body>
</html>
"""


class PlaygroundHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(body.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/status":
            self._send_json({"live": has_api_key(), "default_model": DEFAULT_MODEL})
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        try:
            payload = self._read_json()
            if self.path == "/api/chat":
                result = call_model(
                    messages=payload.get("messages", []),
                    model=payload.get("model", DEFAULT_MODEL),
                    temperature=float(payload.get("temperature", 0.7)),
                    max_tokens=int(payload.get("max_tokens", 150)),
                )
                self._send_json(result)
            elif self.path == "/api/experiment":
                kind = payload.get("kind", "system")
                items = []
                if kind == "system":
                    cases = [
                        ("Beginner-friendly tutor", "Explain concepts using a short everyday analogy for a 10-year-old."),
                        ("Strict technical reference", "Respond with a concise computer science definition in 2 bullet points."),
                        ("JSON-only API", 'Return ONLY valid JSON with keys "concept" and "one_line_summary".'),
                    ]
                    for label, sys_msg in cases:
                        res = call_model(
                            [{"role": "system", "content": sys_msg}, {"role": "user", "content": "Explain recursion."}],
                            temperature=0.3,
                            max_tokens=120,
                        )
                        items.append({"label": label, **res})
                elif kind == "max_tokens":
                    for limit in (25, 150):
                        res = call_model(
                            [
                                {"role": "system", "content": "You are a senior Python engineer."},
                                {"role": "user", "content": "List 5 tips for writing clean Python code with a brief explanation for each."},
                            ],
                            temperature=0.3,
                            max_tokens=limit,
                        )
                        items.append({"label": f"max_tokens = {limit}", **res})
                else:
                    for temp in (0.0, 0.7, 1.3):
                        res = call_model(
                            [
                                {"role": "system", "content": "You are a creative copywriter."},
                                {"role": "user", "content": "Invent a one-sentence tagline for a coffee shop run by robots."},
                            ],
                            temperature=temp,
                            max_tokens=60,
                        )
                        items.append({"label": f"temperature = {temp}", **res})
                self._send_json({"items": items})
            elif self.path == "/api/compare-temperatures":
                prompt = payload.get("prompt", "Write a one-sentence opening line for a sci-fi mystery novel.")
                temps = [float(t) for t in payload.get("temperatures", [0.0, 0.5, 1.0, 1.4])]
                runs = max(1, min(5, int(payload.get("runs", 3))))
                results = []
                for temp in temps:
                    samples = []
                    tokens = 0
                    for _ in range(runs):
                        res = call_model(
                            [
                                {"role": "system", "content": "You are a concise, imaginative writer."},
                                {"role": "user", "content": prompt},
                            ],
                            temperature=temp,
                            max_tokens=80,
                        )
                        samples.append(res["content"])
                        tokens += res["usage"]["total_tokens"]
                    all_words = [w.lower().strip(".,!?;:\"'()[]{}") for s in samples for w in s.split()]
                    div = round(len(set(all_words)) / len(all_words), 3) if all_words else 0.0
                    results.append(
                        {
                            "temperature": temp,
                            "runs": runs,
                            "unique_outputs": len(set(samples)),
                            "unique_word_ratio": div,
                            "total_tokens": tokens,
                            "samples": samples,
                        }
                    )
                self._send_json({"results": results})
            else:
                self._send_json({"error": "Not found"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), PlaygroundHandler)
    print(f"OpenAI API Starter Playground running at http://localhost:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
