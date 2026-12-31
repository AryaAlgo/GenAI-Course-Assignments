---
title: NovaTech GenAI Assistant
emoji: 🚀
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.41.1
app_file: app.py
pinned: false
---

# Assignment 39: GenAI App Deployment (Streamlit Cloud & Hugging Face Spaces)

## Live Deployment Links *(Replace with your live URLs after deploying)*
- **GitHub Repository:** `https://github.com/AryaAlgo/GenAI-Course-Assignments/tree/main/GenAI-Task39-Aryan`
- **Streamlit Cloud Live URL:** `https://<your-app-name>.streamlit.app`
- **Hugging Face Spaces Live URL:** `https://huggingface.co/spaces/<your-hf-username>/novatech-genai-assistant`

## Overview
This project packages a lightweight, production-ready **GenAI Chat & Document Q&A Assistant (`app.py`)** engineered to deploy smoothly on both **Streamlit Community Cloud** (Task 1) and **Hugging Face Spaces** (Task 2), along with a comprehensive platform comparison (Task 3).

It supports **Groq** (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) and **OpenAI** (`gpt-4o-mini`, `gpt-4o`), reads API keys seamlessly from both `st.secrets` (Streamlit Cloud) and `os.environ` (Hugging Face Spaces / local `.env`), handles PDF/TXT uploads with lightweight TF-IDF retrieval (zero heavy PyTorch downloads), and falls back gracefully to a **Demo Preview Mode** if no API key is configured yet.

## Folder Structure
```text
GenAI-Task39-Aryan/
├── app.py                                   # Main Streamlit GenAI Chat & Document Q&A app
├── rag_utils.py                             # PDF/TXT loader, chunker, TF-IDF retriever & LangChain LLM caller
├── requirements.txt                         # Minimal, fast-installing dependencies for Cloud & HF Spaces
├── assignment39_deployment_comparison.ipynb # Pre-deployment check, deployment steps & Task 3 comparison
├── .streamlit/
│   └── config.toml                          # Clean Streamlit UI theme configuration
├── data/
│   └── novatech_ai_guide.txt                # Built-in sample knowledge base for instant live URL testing
├── .env.example                             # Local environment variable template
├── .gitignore                               # Excludes .env, .streamlit/secrets.toml, and caches
└── README.md                                # HF Spaces YAML frontmatter + full deployment & comparison guide
```

## Run Locally
```bash
pip3 install -r requirements.txt
cp .env.example .env            # Optional: add GROQ_API_KEY or OPENAI_API_KEY
streamlit run app.py
```

---

## Task 1: Deployment on Streamlit Cloud
1. **Push to GitHub:** Ensure `app.py`, `rag_utils.py`, `requirements.txt`, `.streamlit/config.toml`, `data/novatech_ai_guide.txt`, and `README.md` are pushed to your GitHub repository.
2. **Deploy on Streamlit Cloud:**
   - Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app -> Deploy a public app from GitHub**.
   - Select your repository, branch (`main`), and main file path (`GenAI-Task39-Aryan/app.py`, or `app.py` if in a dedicated repo).
3. **Add Secrets:** Open **Advanced settings -> Secrets** and paste:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_groq_key"
   # Optional:
   OPENAI_API_KEY = "sk_your_actual_openai_key"
   ```
4. **Verify Live URL:** Click **Deploy**, test both **Document Q&A (RAG)** (with the built-in sample doc and an uploaded PDF) and **General Chat**, and update the Streamlit Cloud link at the top of this `README.md`.

---

## Task 2: Deployment on Hugging Face Spaces
1. **Create a New Space:** Go to [huggingface.co/spaces](https://huggingface.co/spaces) -> **+ New Space**, select **Streamlit** as the SDK, choose **CPU basic (Free)** hardware, and set visibility to **Public**.
2. **Upload Files or Push via Git:**
   - Upload all files from `GenAI-Task39-Aryan/` (`app.py`, `rag_utils.py`, `requirements.txt`, `README.md`, `.streamlit/config.toml`, and `data/novatech_ai_guide.txt`) — **or** push via Git:
     ```bash
     git remote add hf https://huggingface.co/spaces/<your-hf-username>/<your-space-name>
     git push hf main
     ```
3. **`README.md` Configuration:** The YAML metadata block at the very top of this `README.md` (`sdk: streamlit`, `sdk_version: 1.41.1`, `app_file: app.py`) configures Hugging Face Spaces automatically.
4. **Add Secrets & Test:** Go to Space **Settings -> Variables and secrets -> New secret**, add `GROQ_API_KEY` (and/or `OPENAI_API_KEY`), wait for status **Running**, verify the live app, and update the HF Spaces link above.

---

## Task 3: Platform Comparison — Streamlit Cloud vs. Hugging Face Spaces

### 1. Side-by-Side Comparison

| Feature | Streamlit Community Cloud | Hugging Face Spaces |
| :--- | :--- | :--- |
| **Supported Frameworks** | Streamlit only | Streamlit, Gradio, Docker, Static HTML |
| **Git Workflow** | 1-click GitHub connection with automatic redeploy on push | Built-in HF Git repo (GitHub sync optional via Actions or second remote) |
| **Configuration File** | None required (`app.py` + `requirements.txt`) | Requires YAML frontmatter in `README.md` (`sdk: streamlit`, `app_file: app.py`) |
| **Secrets Management** | Streamlit Cloud Secrets UI (`st.secrets`) | Space Settings Secrets (`os.environ`) |
| **Free Tier Hardware** | Shared CPU (~1 GB RAM; no GPU tier) | 2 vCPU / **16 GB RAM** free CPU + paid GPU upgrades (T4, L4, A10G, A100) |
| **Community & Discovery** | Clean standalone `.streamlit.app` URL | Public AI Hub discoverability, model/dataset linking, and iframe embedding |

### 2. Pros & Cons of Each
- **Streamlit Cloud — Pros:** Fastest path from GitHub to live URL; automatic redeploy on every commit; native `st.secrets`; clean, distraction-free web UI for clients.
- **Streamlit Cloud — Cons:** Tight ~1 GB RAM free ceiling (can crash with heavy PyTorch/embedding models); Streamlit-only; no GPU tier; sleeps after inactivity.
- **Hugging Face Spaces — Pros:** Generous 16 GB RAM free tier; easy GPU upgrades; multi-SDK support (Streamlit, Gradio, Docker); great portfolio exposure in the AI community.
- **Hugging Face Spaces — Cons:** Requires `README.md` YAML metadata; extra step to mirror from GitHub; free Spaces sleep after 48 hours of inactivity.

### 3. When to Use Which
- **Use Streamlit Cloud** for lightweight API-driven GenAI apps (Groq/OpenAI/AstraDB) hosted in GitHub where you want instant CI/CD auto-redeployment and a clean standalone URL.
- **Use Hugging Face Spaces** for heavier ML/GenAI workloads needing 16 GB RAM or GPUs (local embeddings/models), custom Docker setups, or maximum visibility in the Hugging Face AI ecosystem.
