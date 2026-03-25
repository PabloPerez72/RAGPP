import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# Load environment variables
load_dotenv()

DATA_PATH = "data"
CHROMA_PATH = "chroma_db"

def main():
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Directorio '{DATA_PATH}' creado. Añade documentos (.txt o .pdf) y vuelve a ejecutar.")
        return

    print("Cargando documentos...")
    documents = []
    
    # Load TXT files
    try:
        txt_loader = DirectoryLoader(DATA_PATH, glob="**/*.txt", loader_cls=TextLoader)
        documents.extend(txt_loader.load())
    except Exception as e:
        print(f"Error cargando TXTs: {e}")

    # Load PDF files
    try:
        pdf_loader = DirectoryLoader(DATA_PATH, glob="**/*.pdf", loader_cls=PyPDFLoader)
        documents.extend(pdf_loader.load())
    except Exception as e:
        print(f"Error cargando PDFs: {e}")

    if len(documents) == 0:
        print(f"No se encontraron documentos en '{DATA_PATH}'. Añade archivos y vuelve a ejecutar.")
        return

    print(f"Se han cargado {len(documents)} documentos.")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"Documentos divididos en {len(chunks)} chunks de texto.")

    # Usando Google Embedding 2 (versión preview según tu clave API)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2-preview")

    print(f"Generando embeddings y guardando en ChromaDB en '{CHROMA_PATH}'...")
    db = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_PATH)
    
    print("¡Base de datos vectorial creada con éxito!")

if __name__ == "__main__":
    main()
