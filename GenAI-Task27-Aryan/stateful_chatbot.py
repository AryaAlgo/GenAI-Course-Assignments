"""Modular Stateful Chatbot with Conversation History & Trimming (Assignment 27).

Implements:
- Multi-provider LLM loader (OpenAI, Groq, Ollama, HuggingFace)
- ChatPromptTemplate with MessagesPlaceholder for dynamic chat history
- History storage as a list of HumanMessage / AIMessage objects
- History trimming by message count OR approximate token budget (trim_messages)
- Reusable StatefulChatbot class and interactive Terminal CLI
"""

import os
from typing import List, Literal

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    trim_messages,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise customer support and Python Q&A assistant. "
    "Use the conversation history to resolve follow-up questions accurately "
    "and keep answers clear and direct."
)


def estimate_token_count(messages: List[BaseMessage]) -> int:
    """Provider-independent approximate token counter (~4 chars/token + message overhead)."""
    total = 0
    for msg in messages:
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        total += max(1, len(text) // 4) + 4
    return total


def get_llm(provider: str | None = None, temperature: float = 0.2):
    """Initialize a LangChain chat model (OpenAI, Groq, Ollama, or HuggingFace)."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()

    if selected == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=temperature,
        )
    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3"),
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


def trim_chat_history(
    messages: List[BaseMessage],
    mode: Literal["messages", "tokens"] = "messages",
    max_limit: int = 6,
) -> List[BaseMessage]:
    """Task 4: Trim oldest messages when message count or token budget is exceeded."""
    if not messages:
        return []

    if mode == "messages":
        return trim_messages(
            messages,
            max_tokens=max_limit,
            strategy="last",
            token_counter=len,
            start_on="human",
            include_system=True,
            allow_partial=False,
        )

    return trim_messages(
        messages,
        max_tokens=max_limit,
        strategy="last",
        token_counter=estimate_token_count,
        start_on="human",
        include_system=True,
        allow_partial=False,
    )


class StatefulChatbot:
    """Task 6: Clean, modular stateful Q&A chatbot with bounded conversation history."""

    def __init__(
        self,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        llm_provider: str | None = None,
        trim_mode: Literal["messages", "tokens"] = "messages",
        trim_limit: int = 6,
        temperature: float = 0.2,
    ):
        self.system_prompt = system_prompt
        self.trim_mode = trim_mode
        self.trim_limit = trim_limit
        self.llm = get_llm(provider=llm_provider, temperature=temperature)

        # Full conversation history stored as a list of HumanMessage & AIMessage objects
        self.chat_history: List[BaseMessage] = []

        # ChatPromptTemplate with MessagesPlaceholder for dynamic history injection
        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=self.system_prompt),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{user_input}"),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def ask(self, user_input: str) -> dict:
        """Trim history, send prompt + trimmed context to LLM, append turn, and return metadata."""
        trimmed_history = trim_chat_history(
            self.chat_history,
            mode=self.trim_mode,
            max_limit=self.trim_limit,
        )
        dropped_count = max(0, len(self.chat_history) - len(trimmed_history))

        response = self.chain.invoke({
            "chat_history": trimmed_history,
            "user_input": user_input,
        })

        # Append latest interaction to full history list
        self.chat_history.append(HumanMessage(content=user_input))
        self.chat_history.append(AIMessage(content=response))

        return {
            "user_input": user_input,
            "response": response,
            "history_used": len(trimmed_history),
            "history_trimmed": dropped_count,
            "history_total": len(self.chat_history),
            "approx_tokens_sent": estimate_token_count(trimmed_history),
        }

    def clear_history(self) -> None:
        """Reset all stored conversation history."""
        self.chat_history.clear()


if __name__ == "__main__":
    bot = StatefulChatbot(trim_mode="messages", trim_limit=6)
    print("Stateful Chatbot Ready (trim_mode=messages, trim_limit=6).")
    print("Type 'clear' to reset history or 'quit' to exit.\n")

    while True:
        q = input("You: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if q.lower() == "clear":
            bot.clear_history()
            print("Conversation history cleared.\n")
            continue
        if not q:
            continue

        result = bot.ask(q)
        print(f"\nAssistant: {result['response']}")
        print(
            f"  [Context sent: {result['history_used']} msgs "
            f"(~{result['approx_tokens_sent']} tokens) | "
            f"Trimmed: {result['history_trimmed']} | "
            f"Stored total: {result['history_total']}]\n"
        )
