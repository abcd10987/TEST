"""
Exercise 2: ReAct-Style Agent with Function Calling & Self-Verification

Entry point. The agent logic lives in the react_agent/ package.
"""

import os
import openai
from dotenv import load_dotenv

from agent import ReActAgent

load_dotenv()


if __name__ == "__main__":
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not found.")
        exit(1)

    client = openai.OpenAI(api_key=api_key)
    agent = ReActAgent(client)

    question = "What is the time complexity of Python's built-in sort (Timsort) in the worst case? If I sort a list of 1 million elements, and each comparison takes 10 nanoseconds, what is the maximum time in milliseconds the sort could take?"
    print(f"Question: {question}\n")

    answer = agent.run(question)

    print("--- Final Answer ---")
    print(answer)
    print("\n--- Agent Trace ---")
    for entry in agent.trace:
        print(entry)
