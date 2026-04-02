# Exercise 2 — Tool-Calling Agent with Self-Verification

A ReAct-style agent using OpenAI native function calling with two tools and a self-verification step.

## Architecture

| Component | Description |
|---|---|
| `ReActAgent` | Main agent loop — calls LLM with tool schemas, dispatches tools, feeds results back, then self-verifies. |
| `calculator` | Safely evaluates math expressions using `eval` with restricted globals. |
| `web_search` | Searches the web via the Tavily API and returns combined result snippets. |

## Agent Loop

```
User question
     │
     ▼
 LLM call (with tool schemas)
     │
     ├── tool_calls? ──► dispatch tool ──► feed result back ──► LLM call again
     │
     └── plain text ──► final answer
                              │
                              ▼
                    Self-verification LLM call
                              │
                    ┌─────────┴─────────┐
                  CORRECT           INCORRECT
                    │                   │
                 return            retry once
```

## Self-Verification

After producing a final answer, the agent issues one more LLM call with the full reasoning trace. The verifier checks:
- Does the answer directly address the question?
- Is it consistent with every tool observation?
- Are there any logical errors or contradictions?

If `INCORRECT`, the agent injects the feedback and retries once.

## Safe Calculator

`eval` is run with `__builtins__` stripped and only `abs` / `round` whitelisted:

```python
allowed_names = {"abs": abs, "round": round}
code = compile(expression, "<string>", "eval")
for name in code.co_names:
    if name not in allowed_names:
        raise NameError(f"Use of {name} not allowed")
result = eval(code, {"__builtins__": {}}, allowed_names)
```

## Setup

```bash
pip install openai tavily-python python-dotenv
```

Create a `.env` file in `react_agent/`:

```
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
```

## Usage

```python
import openai
from agent import ReActAgent

client = openai.OpenAI()
agent = ReActAgent(client)

answer = agent.run("What is 12% of the GDP of France in 2023 (in USD)?")
print(answer)

for entry in agent.trace:
    print(entry)
```

## Sample trace

```
Action: web_search
Action Input: {"query": "GDP of France 2023 USD"}
Observation: France's GDP in 2023 was approximately $2.78 trillion USD...

Action: calculator
Action Input: {"expression": "2.78e12 * 0.12"}
Observation: 333600000000.0

Final Answer: 12% of France's 2023 GDP is approximately $333.6 billion USD.

--- Starting Self-Verification ---
Verification feedback: CORRECT
```

## Run the demo

```bash
cd react_agent/
python exercise2.py
```
