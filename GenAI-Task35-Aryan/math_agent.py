"""Text-to-Math Problem Solver Agent using LangChain (Assignment 35 — Tasks 2 & 3).

Provides:
- LangChain `@tool` wrappers (`calculator` and `algebra_solver`) powered by `math_core.py`
- Multi-provider LLM loader supporting OpenAI (default), Ollama, and HuggingFace
- Stateful `TextToMathAgent` that breaks word problems into steps, executes tools,
  preserves multi-turn math context, and returns step-by-step tool calculations + final answer.
"""

import os
import re
from typing import Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool, tool

from math_core import evaluate_math_expression, solve_simple_equation

load_dotenv()


@tool
def calculator(expression: str) -> str:
    """Evaluate mathematical expressions accurately (arithmetic, percentages, powers, sqrt, rounding).

    Examples: '(14 * 85) + (9 * 25)', '64000 * (1 - 15%) * (1 + 18%)', 'sqrt(225) * 4'.
    """
    try:
        ans = evaluate_math_expression(expression)
        return f"{expression} = {ans}"
    except Exception as err:
        return f"Calculator error for '{expression}': {err}"


@tool
def algebra_solver(equation: str) -> str:
    """Solve simple single-variable linear or quadratic algebra equations containing '='.

    Examples: '4x + 9 = 37', '5x - 12 = 2x + 9', 'x^2 - 5x + 6 = 0'.
    """
    try:
        sol = solve_simple_equation(equation)
        return f"Solution for ({equation}): {sol}"
    except Exception as err:
        return f"Algebra solver error for '{equation}': {err}"


def get_math_tools() -> List[BaseTool]:
    """Return the list of math tools bound to the Text-to-Math Agent."""
    return [calculator, algebra_solver]


def get_llm(provider: Optional[str] = None, temperature: float = 0.0):
    """Task 2: Initialize LLM from OpenAI (default), Ollama, or HuggingFace."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()

    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            temperature=temperature,
        )
    if selected in ("huggingface", "hf"):
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        endpoint = HuggingFaceEndpoint(
            repo_id=os.getenv("HF_MODEL", "HuggingFaceH4/zephyr-7b-beta"),
            temperature=max(temperature, 0.01),
            max_new_tokens=512,
        )
        return ChatHuggingFace(llm=endpoint)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=temperature,
    )


MATH_SYSTEM_PROMPT = (
    "You are a precise step-by-step Text-to-Math Problem Solver Agent.\n"
    "For every user math question or follow-up:\n"
    "1. Understand the word problem and check conversation history for any previously computed values.\n"
    "2. Break the problem down into clear, numbered steps.\n"
    "3. ALWAYS call the `calculator` tool for numerical computations and `algebra_solver` for equations — "
    "do NOT compute multi-step arithmetic mentally.\n"
    "4. Present the step-by-step breakdown clearly and conclude with a bold **Final Answer**."
)

REACT_MATH_TEMPLATE = """You are a precise step-by-step Text-to-Math Problem Solver Agent.
You have access to the following math tools:

{tools}

Conversation History:
{history}

Use this exact format:
Question: the math question to solve
Thought: break the problem into steps and decide which tool to call
Action: one of [{tool_names}]
Action Input: the exact expression or equation for the tool
Observation: the tool result
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I now have all verified calculations for the final answer
Final Answer: clear step-by-step solution ending with the final numerical answer

Question: {input}
Thought:{agent_scratchpad}"""


class TextToMathAgent:
    """Conversational Text-to-Math Problem Solver Agent supporting tool-calling & ReAct fallback."""

    def __init__(
        self,
        llm_provider: Optional[str] = None,
        llm=None,
        max_steps: int = 6,
        max_history_messages: int = 10,
    ):
        self.llm_provider = (llm_provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()
        self.llm = llm or get_llm(provider=self.llm_provider, temperature=0.0)
        self.tools = get_math_tools()
        self.tool_map: Dict[str, BaseTool] = {t.name: t for t in self.tools}
        self.max_steps = max_steps
        self.max_history_messages = max_history_messages

    def _run_tool(self, tool_name: str, tool_args) -> str:
        if tool_name not in self.tool_map:
            return f"Unknown tool '{tool_name}'. Available: {list(self.tool_map.keys())}"
        selected_tool = self.tool_map[tool_name]
        try:
            return str(selected_tool.invoke(tool_args))
        except Exception:
            if isinstance(tool_args, dict) and tool_args:
                return str(selected_tool.invoke(next(iter(tool_args.values()))))
            raise

    def _solve_via_tool_calling(self, question: str, chat_history: List[BaseMessage]) -> dict:
        llm_with_tools = self.llm.bind_tools(self.tools)
        recent_history = list(chat_history[-self.max_history_messages:])
        messages: List[BaseMessage] = [
            SystemMessage(content=MATH_SYSTEM_PROMPT),
            *recent_history,
            HumanMessage(content=question),
        ]

        steps = []
        for step_num in range(1, self.max_steps + 1):
            ai_msg = llm_with_tools.invoke(messages)
            messages.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                final_answer = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
                return {
                    "question": question,
                    "steps": steps,
                    "answer": final_answer.strip(),
                }

            for tc in tool_calls:
                t_name = tc["name"]
                t_args = tc.get("args", {})
                t_id = tc.get("id", f"math_call_{step_num}_{t_name}")
                output = self._run_tool(t_name, t_args)
                steps.append({
                    "step": step_num,
                    "tool": t_name,
                    "input": t_args,
                    "output": output,
                })
                messages.append(ToolMessage(content=output, tool_call_id=t_id, name=t_name))

        final_msg = self.llm.invoke(messages)
        final_text = final_msg.content if isinstance(final_msg.content, str) else str(final_msg.content)
        return {"question": question, "steps": steps, "answer": final_text.strip()}

    def _solve_via_react(self, question: str, chat_history: List[BaseMessage]) -> dict:
        """Fallback ReAct loop for models (e.g., certain HuggingFace endpoints) without native tool binding."""
        prompt = PromptTemplate.from_template(REACT_MATH_TEMPLATE)
        chain = prompt | self.llm | StrOutputParser()

        tools_desc = "\n".join(f"- {t.name}: {t.description}" for t in self.tools)
        tool_names = ", ".join(t.name for t in self.tools)
        history_str = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
            for m in chat_history[-self.max_history_messages:]
        ) or "None"

        scratchpad = ""
        steps = []
        for step_num in range(1, self.max_steps + 1):
            raw = chain.invoke({
                "tools": tools_desc,
                "tool_names": tool_names,
                "history": history_str,
                "input": question,
                "agent_scratchpad": scratchpad,
            })
            if "Observation:" in raw:
                raw = raw.split("Observation:")[0].strip()

            final_match = re.search(r"Final Answer:\s*(.*)", raw, flags=re.DOTALL)
            if final_match:
                return {"question": question, "steps": steps, "answer": final_match.group(1).strip()}

            action_match = re.search(r"Action:\s*([^\n]+)", raw)
            input_match = re.search(r"Action Input:\s*(.+)", raw, flags=re.DOTALL)
            if action_match and input_match:
                t_name = action_match.group(1).strip().strip("`\"'")
                t_input = input_match.group(1).strip().splitlines()[0].strip().strip("\"'")
                obs = self._run_tool(t_name, t_input)
                steps.append({"step": step_num, "tool": t_name, "input": t_input, "output": obs})
                scratchpad += f"{raw}\nObservation: {obs}\nThought:"
            else:
                scratchpad += f"{raw}\nObservation: Provide Action + Action Input or Final Answer.\nThought:"

        return {
            "question": question,
            "steps": steps,
            "answer": "Unable to complete math reasoning within the step limit.",
        }

    def solve(
        self,
        question: str,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> dict:
        """Solve a word problem, percentage, algebra equation, or follow-up question step-by-step."""
        history = list(chat_history or [])
        if hasattr(self.llm, "bind_tools") and self.llm_provider != "huggingface":
            try:
                return self._solve_via_tool_calling(question, history)
            except NotImplementedError:
                return self._solve_via_react(question, history)
        return self._solve_via_react(question, history)


if __name__ == "__main__":
    print("Text-to-Math Problem Solver Agent (CLI). Type 'quit' to exit.\n")
    agent = TextToMathAgent()
    history: List[BaseMessage] = []

    while True:
        q = input("Math Question: ").strip()
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        res = agent.solve(q, chat_history=history)
        if res["steps"]:
            print("\nTool Calculations:")
            for s in res["steps"]:
                print(f"  Step {s['step']} [{s['tool']}]: {s['output']}")
        print(f"\nAnswer:\n{res['answer']}\n")
        history.append(HumanMessage(content=q))
        history.append(AIMessage(content=res["answer"]))
