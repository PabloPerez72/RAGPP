import sys
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

load_dotenv()

CHROMA_PATH = "chroma_db"

PROMPT_TEMPLATE = """
Eres un asistente experto que responde de forma útil y profesional.
Responde a la pregunta del usuario utilizando ÚNICAMENTE el siguiente contexto.
Si la respuesta no se encuentra en el contexto, simplemente di "No tengo suficiente información en mis documentos para responder a esa pregunta." y no inventes la respuesta.

Contexto proporcionado:
{0}

Pregunta del usuario:
{1}
"""

def ask_rag(query_text: str) -> str:
    # Cargar Embeddings (Google Embedding 2) y base local ChromaDB
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2-preview")
    
    try:
        db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    except Exception as e:
        return f"Error cargando ChromaDB: {e}. Asegúrate de haber ejecutado ingest.py antes."

    # Recuperar documentos similares manualmente
    docs = db.similarity_search(query_text, k=15)
    context_text = "\n\n---\n\n".join([doc.page_content for doc in docs])

    # Formatear el prompt final
    prompt = PROMPT_TEMPLATE.format(context_text, query_text)

    # Cargar el LLM de Gemini e invocarlo directamente (evitando imports rotos de langchain.chains)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return f"Error contactando a Gemini: {e}"

def main():
    if len(sys.argv) < 2:
        print("Uso: python rag.py \"Tu pregunta aquí\"")
        return

    query_text = sys.argv[1]

    print(f"Buscando respuesta a: '{query_text}'...")
    respuesta = ask_rag(query_text)
    
    print("\n=== RESPUESTA ===")
    print(respuesta)
    print("=================")

if __name__ == "__main__":
    main()
