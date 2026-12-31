"""YouTube Content RAG Chatbot (Assignment 23 — Part 4: Tasks 7–10).

Uses LangChain, OpenAI (ChatOpenAI + OpenAIEmbeddings), and FAISS to:
1. Load a YouTube video's transcript via YoutubeLoader
2. Split the transcript using RecursiveCharacterTextSplitter
3. Embed chunks with OpenAIEmbeddings and index them in FAISS
4. Answer user questions strictly grounded in the video transcript while
   maintaining multi-turn conversation history and handling unknown questions gracefully.
"""

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import YoutubeLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_YOUTUBE_URL = "https://www.youtube.com/watch?v=aircAruvnKk"


class YouTubeRAGChatbot:
    """Conversational RAG chatbot grounded strictly in a YouTube video's transcript."""

    def __init__(
        self,
        youtube_url=DEFAULT_YOUTUBE_URL,
        chat_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
        chunk_size=1000,
        chunk_overlap=200,
        top_k=4,
    ):
        self.youtube_url = youtube_url
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

        self.llm = ChatOpenAI(model=chat_model, temperature=0)
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.chat_history = []
        self.chunks = []
        self.vectorstore = None
        self.retriever = None

        self._contextualize_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Given the conversation history and the latest user question, rewrite the "
                "question into a standalone search query that can be understood without the "
                "chat history. Do NOT answer the question—only return the standalone query.",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ])

        self._qa_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a helpful YouTube video assistant. Answer the user's question ONLY "
                "using the transcript excerpts provided in the Context below. "
                "If the answer is not present in the context, respond clearly with: "
                "\"I'm sorry, that information is not covered in this YouTube video's transcript.\" "
                "Do not fabricate facts outside the transcript.\n\n"
                "Context:\n{context}",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ])

        self._contextualize_chain = self._contextualize_prompt | self.llm | StrOutputParser()
        self._qa_chain = self._qa_prompt | self.llm | StrOutputParser()

    def build_index(self, persist_dir=None):
        """Task 7 & 8: Load YouTube transcript, split into chunks, embed, and store in FAISS."""
        loader = YoutubeLoader.from_youtube_url(
            self.youtube_url,
            add_video_info=False,
            language=["en", "en-US", "en-GB"],
        )
        raw_docs = loader.load()
        if not raw_docs:
            raise ValueError(f"No English transcript found for video: {self.youtube_url}")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.chunks = splitter.split_documents(raw_docs)
        self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings)
        if persist_dir:
            self.vectorstore.save_local(persist_dir)

        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": self.top_k, "fetch_k": max(self.top_k * 3, 10)},
        )
        return len(self.chunks)

    def _rewrite_query(self, question):
        """Contextualize follow-up questions using conversation history."""
        if not self.chat_history:
            return question
        return self._contextualize_chain.invoke({
            "chat_history": self.chat_history,
            "question": question,
        }).strip()

    def ask(self, question):
        """Task 9: Retrieve relevant transcript chunks, generate grounded answer, and update memory."""
        if self.retriever is None:
            raise RuntimeError("Index not built yet. Call .build_index() first.")

        standalone_query = self._rewrite_query(question)
        retrieved_docs = self.retriever.invoke(standalone_query)
        context_text = "\n\n---\n\n".join(
            f"[Chunk {i + 1}] {doc.page_content}"
            for i, doc in enumerate(retrieved_docs)
        )

        answer = self._qa_chain.invoke({
            "context": context_text,
            "chat_history": self.chat_history,
            "question": question,
        })

        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))
        return answer, retrieved_docs

    def reset_history(self):
        """Clear stored conversation context."""
        self.chat_history = []


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found. Set it in .env or your shell environment.")
        raise SystemExit(1)

    url = input(f"Enter YouTube URL [Press Enter for default: {DEFAULT_YOUTUBE_URL}]: ").strip()
    bot = YouTubeRAGChatbot(youtube_url=url or DEFAULT_YOUTUBE_URL)
    print("Loading YouTube transcript and building FAISS vector store...")
    num_chunks = bot.build_index()
    print(f"Ready! Indexed {num_chunks} transcript chunks. Type 'quit' to exit.\n")

    while True:
        user_q = input("You: ").strip()
        if user_q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_q:
            continue
        reply, sources = bot.ask(user_q)
        print(f"\nAssistant: {reply}")
        print(f"  [Grounded in {len(sources)} retrieved transcript chunks]\n")
