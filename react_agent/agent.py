"""
ReAct Agent with OpenAI Function Calling & Self-Verification.

Flow:
  1. Send user question to LLM with tool schemas.
  2. If LLM returns tool_calls → execute tools, feed results back.
  3. If LLM returns plain text → treat as final answer.
  4. Self-verify: issue one more LLM call with the full trace.
     If INCORRECT, retry once with correction feedback.
"""

import json
import openai
from typing import Any, Dict, List, Tuple

from tools.registry import TOOL_SCHEMAS, TOOL_DISPATCH


class ReActAgent:
    """ReAct agent using OpenAI native function calling with self-verification."""

    MODEL = "gpt-4o-mini"

    def __init__(self, llm_client: openai.OpenAI):
        self.client = llm_client
        self.trace: List[str] = []

        self.system_prompt = (
            "You are a helpful AI assistant with access to tools. "
            "Use tools whenever you need external information or to perform computations. "
            "Think step-by-step before deciding whether to call a tool. "
            "Once you have enough information to fully address the user's question, "
            "respond with a clear, concise final answer in plain text — do not call any more tools."
        )

    # ------------------------------------------------------------------
    # LLM helpers
    # ------------------------------------------------------------------

    def _chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Any = None,
        temperature: float = 0.7,
    ):
        """Call the LLM and return the raw response message."""
        kwargs: Dict[str, Any] = {
            "model": self.MODEL,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message

    def _call_llm_text(self, messages: List[Dict[str, Any]]) -> str:
        """Simple text-only LLM call (used for verification, temperature=0)."""
        msg = self._chat(messages, temperature=0.0)
        return msg.content or ""

    # ------------------------------------------------------------------
    # Self-verification
    # ------------------------------------------------------------------

    def _self_verify(
        self, question: str, proposed_answer: str, trace: List[str]
    ) -> Tuple[bool, str]:
        """Issue one more LLM call to verify the answer against the full trace."""
        trace_text = "\n".join(trace)
        verify_prompt = f"""Question: {question}

Reasoning trace and tool observations:
{trace_text}

Proposed Answer: {proposed_answer}

Verify the Proposed Answer against the trace above:
- Does it directly address the original question?
- Is it consistent with every tool observation in the trace?
- Are there any logical errors, contradictions, or unsupported claims?

Trust tool observations as ground truth — do not reject an answer solely because you cannot independently verify a retrieved fact.

Output exactly 'CORRECT' if the answer is sound.
Otherwise output 'INCORRECT' followed by a brief explanation of the specific issue."""

        feedback = self._call_llm_text([
            {
                "role": "system",
                "content": (
                    "You are a strict verification assistant. "
                    "Verify the answer based on the observations in the trace."
                ),
            },
            {"role": "user", "content": verify_prompt},
        ])

        if feedback.strip().upper().startswith("CORRECT"):
            return True, feedback
        return False, feedback

    # ------------------------------------------------------------------
    # Main agent loop
    # ------------------------------------------------------------------

    def run(self, question: str) -> str:
        """Run the agent loop with function calling and self-verification."""
        self.trace = []
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]

        max_steps = 15
        max_verify_attempts = 2
        step = 0
        verify_attempts = 0

        while step < max_steps:
            step += 1

            # Call LLM with tools
            response_msg = self._chat(messages, tools=TOOL_SCHEMAS)

            # ---- Handle tool calls ----
            if response_msg.tool_calls:
                messages.append(response_msg)

                for tool_call in response_msg.tool_calls:
                    fn_name = tool_call.function.name
                    fn_args = json.loads(tool_call.function.arguments)

                    self.trace.append(
                        f"Action: {fn_name}\n"
                        f"Action Input: {json.dumps(fn_args)}"
                    )

                    # Execute tool
                    if fn_name in TOOL_DISPATCH:
                        result = TOOL_DISPATCH[fn_name](fn_args)
                    else:
                        result = f"Error: Unknown tool '{fn_name}'"

                    self.trace.append(f"Observation: {result}")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })

                continue  # Let LLM reason about tool results

            # ---- No tool calls → final answer ----
            final_answer = response_msg.content or ""
            self.trace.append(f"Final Answer: {final_answer}")
            messages.append({"role": "assistant", "content": final_answer})

            # Self-verification
            self.trace.append("--- Starting Self-Verification ---")
            is_correct, feedback = self._self_verify(
                question, final_answer, self.trace
            )
            self.trace.append(f"Verification feedback: {feedback}")

            if is_correct:
                return final_answer

            # Retry once
            verify_attempts += 1
            if verify_attempts >= max_verify_attempts:
                return final_answer  # Return best effort

            self.trace.append("\n--- Retrying after self-verification failure ---")
            correction_prompt = (
                "The verification found an issue with your answer. "
                "Please use the tools again if needed to correct it. "
                f"Feedback:\n{feedback}\n"
                "Provide a corrected final answer."
            )
            messages.append({"role": "user", "content": correction_prompt})

        return "Failed to produce an answer within the step limit."
