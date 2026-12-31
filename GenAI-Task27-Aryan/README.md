# Assignment 27: Chatbots with Conversation History using LangChain

## Overview
This submission implements stateful chatbot conversation management across all 3 parts (Tasks 1–7) of Assignment 27 using **LangChain** (`ChatPromptTemplate`, `MessagesPlaceholder`, message lists, and `trim_messages`). It includes a step-by-step notebook (`assignment27_chatbots_conversation_history.ipynb`), a clean modular `StatefulChatbot` class + CLI (`stateful_chatbot.py`), and an optional Streamlit chat UI (`app.py`).

## Folder Structure
```text
GenAI-Task27-Aryan/
├── assignment27_chatbots_conversation_history.ipynb  # Complete notebook covering Parts 1–3 (Tasks 1–7)
├── stateful_chatbot.py                               # Reusable StatefulChatbot class, trimming utilities & CLI
├── app.py                                            # Optional minimal Streamlit chat interface (Task 6)
├── requirements.txt                                  # Python & LangChain dependencies
├── .env.example                                      # Environment template (OpenAI / Groq / Ollama / HuggingFace)
├── .gitignore                                        # Excludes .env and local caches
└── README.md                                         # Documentation & run instructions
```

## Tasks Covered
### Part 1 — Messages & Message Placeholders
1. **Task 1 (Understanding Chat Messages):** Conceptual explanation of `SystemMessage`, `HumanMessage`, `AIMessage`, and why role-typed message prompting outperforms flat single-string prompts.
2. **Task 2 (`MessagesPlaceholder` Usage):** Builds a `ChatPromptTemplate` with `MessagesPlaceholder(variable_name="chat_history", optional=True)`, injects dynamic conversation history, and tests across 3 customer support turns.

### Part 2 — Conversation History Management
3. **Task 3 (Basic Message History):** Stores turns in a Python list, appends `HumanMessage` and `AIMessage` after every turn, and passes the full history to the LLM.
4. **Task 4 (Trimming Chat History):** Implements `trim_chat_history()` using LangChain's `trim_messages` supporting **both** max past message count (`token_counter=len`) and approximate token length (`estimate_token_count`), trimming oldest turns while keeping `HumanMessage`-first alignment, and verifies accurate responses afterward.

### Part 3 — Q&A Chatbot with Message History & Insights
5. **Task 5 (Q&A Chatbot):** Tests multi-turn follow-up context resolution with `"Explain Python lists"`, `"Give an example"`, `"What about tuples?"`, and `"Compare the two in 2 short bullet points."`.
6. **Task 6 (Mini Project — Stateful Chatbot Application):** Packaged as both `stateful_chatbot.py` (clean modular class + interactive CLI) and `app.py` (optional Streamlit chat UI with live message-count / token trimming controls).
7. **Task 7 (Observations & Insights):** Concise answers covering why chat history matters, long memory vs. performance trade-offs, when to summarize vs. trim, and `MessagesPlaceholder` vs. memory.

## How to Run Locally
1. Install dependencies & configure `.env`:
   ```bash
   pip3 install -r requirements.txt
   cp .env.example .env
   # Add OPENAI_API_KEY (or set LLM_PROVIDER=groq / ollama / huggingface)
   ```
2. Run the **Terminal CLI Chatbot**:
   ```bash
   python3 stateful_chatbot.py
   ```
3. Or launch the optional **Streamlit Chat UI**:
   ```bash
   streamlit run app.py
   ```
4. Execute and save all live outputs inside the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace assignment27_chatbots_conversation_history.ipynb
   ```
