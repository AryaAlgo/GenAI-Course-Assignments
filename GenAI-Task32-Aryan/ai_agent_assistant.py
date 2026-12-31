"""AI Agent Assistant with Tool Binding, Tool Calling & ReAct Reasoning (Assignment 32).

Implements:
- Multi-provider LLM loader supporting OpenAI (default), Groq, or local Ollama
- Part 3 (Tasks 5 & 6): `run_tool_calling_flow()` demonstrating
  User Query -> LLM (`bind_tools`) -> Tool Selection -> Tool Execution -> Final Answer
- Part 4 (Tasks 8 & 9): ReAct AI Agent (`Thought -> Action -> Action Input -> Observation -> Final Answer`)
  using LangChain's `create_react_agent` + `AgentExecutor` (with resilient compatibility wrapper)
- Part 5 (Task 10): Interactive CLI AI Assistant Agent that automatically chooses tools
"""

import os
import re
from typing import Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool

from custom_tools import NovaTechToolkit, ensure_company_db, get_builtin_tools

load_dotenv()

# Task 8: Explicit ReAct-Style Prompt Template
REACT_PROMPT_TEMPLATE = """Answer the following question as accurately as possible using the available tools.
You have access to the following tools:

{tools}

Use the following exact format on every step:

Question: the input question you must answer
Thought: explain your reasoning and decide whether you need a tool or already have enough information
Action: the action to take, should be one of [{tool_names}]
Action Input: the exact input string to pass to the action
Observation: the result returned by the action
... (this Thought/Action/Action Input/Observation cycle can repeat multiple times)
Thought: I now know the final answer
Final Answer: the clear, complete final answer to the original question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""


def get_llm(provider: Optional[str] = None, temperature: float = 0.0):
    """Initialize a tool-calling capable LLM (OpenAI default, Groq, or Ollama)."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()

    if selected == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=temperature,
        )
    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=temperature,
    )


def get_all_agent_tools(include_web_search: bool = True) -> List[BaseTool]:
    """Combine NovaTech custom toolkit tools with built-in Wikipedia (and optional web search)."""
    ensure_company_db()
    toolkit = NovaTechToolkit(include_calculator=True)
    tools: List[BaseTool] = list(toolkit.get_tools())

    try:
        builtins = get_builtin_tools()
        tools.append(builtins["wikipedia"])
        if include_web_search:
            tools.append(builtins["web_search"])
    except Exception:
        # Fallback cleanly if optional web/wiki packages are missing
        pass

    return tools


# ---------------------------------------------------------------------------
# PART 3 — Task 5 & Task 6: Explicit Tool Binding & Tool Calling Flow
# ---------------------------------------------------------------------------
def run_tool_calling_flow(
    query: str,
    llm,
    tools: List[BaseTool],
    max_rounds: int = 5,
    verbose: bool = True,
) -> dict:
    """Demonstrate User Query -> LLM (bind_tools) -> Tool Selection -> Tool Execution -> Final Answer."""
    tool_map: Dict[str, BaseTool] = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are NovaTech's helpful AI assistant. Use the bound tools whenever "
                "external facts, company policies, employee database lookups, current date/time, "
                "or exact calculations are required. You may call multiple tools if needed."
            )
        ),
        HumanMessage(content=query),
    ]

    trace_steps = []
    if verbose:
        print(f"User Query: {query}")

    for step in range(1, max_rounds + 1):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            final_answer = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
            if verbose:
                print(f"Final Answer: {final_answer}")
            return {
                "query": query,
                "steps": trace_steps,
                "final_answer": final_answer,
            }

        for tc in tool_calls:
            t_name = tc["name"]
            t_args = tc.get("args", {})
            t_id = tc.get("id", f"call_{step}_{t_name}")

            if t_name in tool_map:
                selected_tool = tool_map[t_name]
                # Support both dict-arg tools and single-string tools cleanly
                try:
                    tool_output = selected_tool.invoke(t_args)
                except Exception:
                    first_val = next(iter(t_args.values()), "") if isinstance(t_args, dict) else t_args
                    tool_output = selected_tool.invoke(first_val)
            else:
                tool_output = f"Error: Tool '{t_name}' is not registered."

            step_record = {
                "round": step,
                "tool": t_name,
                "args": t_args,
                "output": str(tool_output),
            }
            trace_steps.append(step_record)

            if verbose:
                print(f"  [Round {step} | Tool Selected] {t_name}({t_args})")
                preview = str(tool_output).replace("\n", " ")[:180]
                print(f"  [Round {step} | Tool Output]   {preview}")

            messages.append(
                ToolMessage(content=str(tool_output), tool_call_id=t_id, name=t_name)
            )

    # Final synthesis if max_rounds hit
    final_msg = llm.invoke(messages)
    final_text = final_msg.content if isinstance(final_msg.content, str) else str(final_msg.content)
    return {"query": query, "steps": trace_steps, "final_answer": final_text}


# ---------------------------------------------------------------------------
# PART 4 — Task 8 & Task 9: ReAct AI Agent (Thought -> Action -> Observation -> Answer)
# ---------------------------------------------------------------------------
class TransparentReActExecutor:
    """Version-proof LangChain ReAct loop matching AgentExecutor's `.invoke({'input': ...})` API.

    Used automatically as a clean fallback if `AgentExecutor` is unavailable in newer LangChain 1.x setups.
    """

    def __init__(self, llm, tools: List[BaseTool], prompt: PromptTemplate, max_iterations: int = 6, verbose: bool = True):
        self.llm = llm
        self.tools = tools
        self.tool_map = {t.name: t for t in tools}
        self.prompt = prompt
        self.max_iterations = max_iterations
        self.verbose = verbose

        self.tools_desc = "\n".join(f"- {t.name}: {t.description}" for t in tools)
        self.tool_names = ", ".join(t.name for t in tools)
        self._chain = self.prompt | self.llm | StrOutputParser()

    def invoke(self, inputs: dict) -> dict:
        question = inputs["input"]
        scratchpad = ""
        intermediate_steps = []

        if self.verbose:
            print(f"\n> Entering ReAct AgentExecutor chain...\nQuestion: {question}")

        for _ in range(self.max_iterations):
            raw_text = self._chain.invoke({
                "tools": self.tools_desc,
                "tool_names": self.tool_names,
                "input": question,
                "agent_scratchpad": scratchpad,
            })

            # Stop before hallucinated Observation if the model kept generating past Action Input
            if "Observation:" in raw_text:
                raw_text = raw_text.split("Observation:")[0].strip()

            if self.verbose:
                print(f"Thought:{raw_text}" if not raw_text.lstrip().startswith("Thought:") else raw_text)

            final_match = re.search(r"Final Answer:\s*(.*)", raw_text, flags=re.DOTALL)
            if final_match:
                final_answer = final_match.group(1).strip()
                if self.verbose:
                    print("> Finished ReAct chain.")
                return {
                    "input": question,
                    "output": final_answer,
                    "intermediate_steps": intermediate_steps,
                }

            action_match = re.search(r"Action:\s*([^\n]+)", raw_text)
            input_match = re.search(r"Action Input:\s*(.+)", raw_text, flags=re.DOTALL)

            if action_match and input_match:
                action_name = action_match.group(1).strip().strip("`\"'")
                action_input = input_match.group(1).strip().splitlines()[0].strip().strip("\"'")

                if action_name in self.tool_map:
                    try:
                        observation = str(self.tool_map[action_name].invoke(action_input))
                    except Exception as err:
                        observation = f"Tool execution error: {err}"
                else:
                    observation = f"Invalid tool '{action_name}'. Choose one of: {self.tool_names}"

                intermediate_steps.append(((action_name, action_input), observation))
                if self.verbose:
                    print(f"Observation: {observation}\n")

                scratchpad += f"{raw_text}\nObservation: {observation}\nThought:"
            else:
                scratchpad += (
                    f"{raw_text}\nObservation: Format error. Please output either "
                    "Action + Action Input OR Final Answer.\nThought:"
                )

        return {
            "input": question,
            "output": "Reached maximum ReAct reasoning iterations without a final answer.",
            "intermediate_steps": intermediate_steps,
        }


def build_react_agent(llm, tools: List[BaseTool], verbose: bool = True, max_iterations: int = 6):
    """Task 8: Build a ReAct AI Agent with explicit Thought -> Action -> Observation -> Answer prompt."""
    react_prompt = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)

    # Prefer official LangChain create_react_agent + AgentExecutor (LangChain 0.3.x or langchain_classic)
    try:
        try:
            from langchain.agents import AgentExecutor, create_react_agent
        except ImportError:
            from langchain_classic.agents import AgentExecutor, create_react_agent

        agent = create_react_agent(llm=llm, tools=tools, prompt=react_prompt)
        return AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=verbose,
            max_iterations=max_iterations,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )
    except ImportError:
        # Clean version-proof ReAct executor if langchain.agents / langchain_classic is not installed
        return TransparentReActExecutor(
            llm=llm,
            tools=tools,
            prompt=react_prompt,
            max_iterations=max_iterations,
            verbose=verbose,
        )


# ---------------------------------------------------------------------------
# PART 5 — Task 10: Interactive AI Assistant Agent CLI
# ---------------------------------------------------------------------------
def run_agent_cli():
    """Interactive Terminal CLI for the NovaTech AI Assistant ReAct Agent."""
    print("=" * 65)
    print("  NovaTech AI Assistant Agent (LangChain ReAct + Custom Toolkit)")
    print("=" * 65)

    llm = get_llm()
    tools = get_all_agent_tools(include_web_search=True)
    agent_executor = build_react_agent(llm=llm, tools=tools, verbose=True)

    print("Attached Tools:", [t.name for t in tools])
    print("Ask factual, calculation, database, or company policy questions. Type 'quit' to exit.\n")

    while True:
        user_q = input("You: ").strip()
        if not user_q:
            continue
        if user_q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        try:
            result = agent_executor.invoke({"input": user_q})
            print(f"\nAssistant Final Answer:\n{result['output']}\n")
        except Exception as err:
            print(f"\nAgent error: {err}\n")


if __name__ == "__main__":
    run_agent_cli()
