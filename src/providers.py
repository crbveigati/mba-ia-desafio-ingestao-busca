"""Escolha do provedor (OpenAI ou Gemini) para embeddings e LLM, via variaveis de ambiente."""
import os

from dotenv import load_dotenv

load_dotenv()


def provider() -> str:
    p = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if p in ("openai", "gemini"):
        return p
    if os.getenv("GOOGLE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        return "gemini"
    return "openai"


def get_embeddings():
    if provider() == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=os.getenv("GOOGLE_EMBEDDING_MODEL", "models/embedding-001"))
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))


def get_llm():
    if provider() == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=os.getenv("GOOGLE_LLM_MODEL", "gemini-2.5-flash-lite"), temperature=0)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini"), temperature=0)
