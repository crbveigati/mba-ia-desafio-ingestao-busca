import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_postgres import PGVector

from providers import get_embeddings, get_llm

load_dotenv()

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def search_prompt(question=None):
    """Monta a busca semantica + LLM.

    Sem argumento, retorna uma funcao ask(pergunta) -> resposta (ou None se a inicializacao falhar).
    Com argumento, ja responde a pergunta.
    """
    try:
        store = PGVector(
            embeddings=get_embeddings(),
            collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME", "documentos_pdf"),
            connection=os.getenv("DATABASE_URL"),
            use_jsonb=True,
        )
        llm = get_llm()
    except Exception as e:  # noqa: BLE001
        print(f"Erro ao inicializar a busca: {type(e).__name__}: {e}")
        return None

    chain = PromptTemplate.from_template(PROMPT_TEMPLATE) | llm | StrOutputParser()

    def ask(pergunta: str) -> str:
        results = store.similarity_search_with_score(pergunta, k=10)
        contexto = "\n\n".join(doc.page_content.strip() for doc, _score in results)
        return chain.invoke({"contexto": contexto, "pergunta": pergunta}).strip()

    if question:
        return ask(question)
    return ask
