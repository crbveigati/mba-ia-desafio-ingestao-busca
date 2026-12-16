# Como executar

Pré-requisitos: Python 3.10+, Docker com Docker Compose e uma API Key da OpenAI **ou** do Google (Gemini).

```bash
# 1. Ambiente virtual e dependências
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Variáveis de ambiente (o .env NÃO vai para o Git)
cp .env.example .env
# edite o .env: OPENAI_API_KEY=... (ou LLM_PROVIDER=gemini e GOOGLE_API_KEY=...)

# 3. Banco PostgreSQL + pgVector
docker compose up -d

# 4. Ingestão do PDF (chunks de 1000 caracteres, overlap 150)
python src/ingest.py

# 5. Chat no terminal (interativo; digite "sair" para encerrar)
python src/chat.py
# ou uma pergunta só:
python src/chat.py "Qual o faturamento da empresa X?"
```

## Como funciona

- `src/ingest.py`: carrega `document.pdf` com `PyPDFLoader`, divide com `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`, gera embeddings (OpenAI `text-embedding-3-small` ou Gemini `models/embedding-001`) e grava no PostgreSQL/pgVector via `langchain_postgres.PGVector`.
- `src/search.py`: vetoriza a pergunta, busca `similarity_search_with_score(pergunta, k=10)`, monta o prompt fixo do enunciado (CONTEXTO + REGRAS) e chama a LLM.
- `src/chat.py`: CLI que mostra `PERGUNTA:` / `RESPOSTA:`.
- `src/providers.py`: escolhe o provedor pelo `.env` (`LLM_PROVIDER`).

Se trocar o modelo de embeddings depois da primeira ingestão, apague a collection (ou `docker compose down -v`) e refaça a ingestão, porque a dimensão dos vetores muda.

O enunciado completo do desafio está no [README.md](README.md).
