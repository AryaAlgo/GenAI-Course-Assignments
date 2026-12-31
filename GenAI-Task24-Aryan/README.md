# Assignment 24: Ollama Chatbot (LangChain + LangSmith)

## LangSmith Trace Screenshot (Google Drive)
- **Google Drive Screenshot Link:** `https://drive.google.com/file/d/<YOUR_SCREENSHOT_LINK>/view?usp=sharing` *(upload your LangSmith screenshot to Drive with Viewer access and paste the link here)*
- **LangSmith Project Name:** `GenAI-Task24-Ollama-Chatbot`
- **Local Model Used:** `llama3` *(or `mistral`)* via Ollama

## Overview
This submission builds a local LLM-powered chatbot using **Ollama** and **LangChain** (`ChatOllama`) with end-to-end observability and trace logging via **LangSmith**. It includes both a standalone basic prompt script (`basic_ollama_chat.py`), a full interactive Streamlit chatbot app (`app.py`), and a step-by-step notebook (`assignment24_ollama_chatbot.ipynb`).

## Folder Structure
```text
GenAI-Task24-Aryan/
├── app.py                              # Interactive Streamlit Chatbot App (Ollama + LangSmith)
├── basic_ollama_chat.py                # Basic LangChain Ollama prompt script (Task 1)
├── assignment24_ollama_chatbot.ipynb   # Step-by-step notebook (basic + multi-turn traced chat)
├── requirements.txt                    # Python dependencies
├── .env.example                        # LangSmith & Ollama environment template
├── .gitignore                          # Excludes .env and local caches
├── screenshots/
│   └── README.txt                      # Checklist for capturing the LangSmith trace screenshot
└── README.md                           # Setup, usage, and LangSmith verification guide
```

## Step-by-Step Setup & Run Guide

### 1. Install and Run Ollama Locally
```bash
# macOS (or download installer from https://ollama.com/download)
brew install ollama

# Start the local Ollama daemon (keep running in Terminal or background)
ollama serve
```

### 2. Pull a Local Model
```bash
ollama pull llama3
# Optional alternative:
# ollama pull mistral
```

### 3. Install Python Dependencies & Configure LangSmith
```bash
pip3 install -r requirements.txt
cp .env.example .env
```
Open `.env`, sign in to [smith.langchain.com](https://smith.langchain.com) -> **Settings -> API Keys -> Create API Key**, and paste your key into `LANGSMITH_API_KEY`.

### 4. Run Basic Prompt Script & Streamlit Chatbot App
```bash
# Run Task 1 basic prompt script (sends a traced prompt to local Ollama):
python3 basic_ollama_chat.py

# Launch the interactive Ollama Chatbot Web App:
streamlit run app.py

# Optional: execute and save outputs in the notebook:
jupyter nbconvert --to notebook --execute --inplace assignment24_ollama_chatbot.ipynb
```

### 5. Capture & Attach LangSmith Screenshot (Step 6)
1. Open [https://smith.langchain.com](https://smith.langchain.com) -> **Tracing Projects** -> **`GenAI-Task24-Ollama-Chatbot`**.
2. Open a trace (`Task1-Basic-Ollama-Prompt` or `Ollama-Streamlit-Chat-Turn`) showing:
   - Project name and run list
   - Input prompt and Ollama response output
   - Trace tree (`ChatPromptTemplate -> ChatOllama -> StrOutputParser`)
   - Latency, tags/metadata, and token metrics
3. Take a full screenshot, save a copy in `screenshots/langsmith_trace.png`, upload it to **Google Drive** (set sharing to *Anyone with the link can view*), and replace the placeholder Drive URL at the top of this `README.md`.
