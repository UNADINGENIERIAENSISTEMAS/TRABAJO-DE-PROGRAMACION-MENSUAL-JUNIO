from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings  # Añadida para evitar NameError

print("🚀 INICIANDO EL CEREBRO PRINCIPAL...\n")

# --- 1. CARGAMOS LA MEMORIA Y LOS EMBEDDINGS (El Bibliotecario) ---
print("📥 1/3 Conectando con la Base de Datos Local...")
modelo_embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
carpeta_bd = "./bd_vectorial"

try:
    
    base_de_datos = Chroma(persist_directory=carpeta_bd, embedding_function=modelo_embeddings)

    # Convertimos la BD en un "Buscador" (Retriever). Le pedimos que nos traiga los 2 mejores bloques
    buscador = base_de_datos.as_retriever(search_kwargs={"k": 2})

    # --- 2. CARGAMOS EL LLM (El Orador) ---
    print("🧠 2/3 Despertando a Llama 3.2...")
    llm = OllamaLLM(model="llama3.2")

    # --- 3. DEFINIMOS LA PERSONALIDAD (El Prompt) ---
    print("🎭 3/3 Configurando la personalidad de la IA...")
    plantilla = """Eres el Asistente Oficial del Laboratorio de IA de la Universidad.
Tu trabajo es responder a las preguntas de los usuarios de forma amable, clara y profesional.

REGLA DE ORO: Responde ÚNICAMENTE basándote en la información del 'Contexto' que te proporciono abajo.
Si la respuesta a la pregunta no está en el Contexto, debes decir textualmente: "Lo siento, no tengo acceso a esa información en el reglamento actual."

Contexto recuperado de la base de datos:
{context}

Pregunta del usuario:
{input}
"""
    prompt = ChatPromptTemplate.from_template(plantilla)

    # Función auxiliar para juntar los textos de los bloques encontrados
    def formatear_documentos(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # --- 4. CONSTRUCCIÓN DE LA CADENA (RAG Pipeline) ---
    # Vinculamos todos los componentes usando LCEL
    cadena_rag = (
        {"context": buscador | formatear_documentos, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

   
    print("=" * 60)
    print("ASISTENTE DE IA INTELIGENTE ACTIVO")
    print("Escribe 'salir' para apagar el sistema.")
    print("=" * 60)

    while True:
        pregunta = input("\n💬 Haz tu pregunta: ")
        
        if pregunta.lower().strip() == 'salir':
            print("👋 Apagando el asistente de IA. ¡Hasta luego!")
            break
            
        if pregunta.strip() == "":
            continue

        print("Thinking... ")
        # Invocamos la cadena pasando la pregunta del usuario
        respuesta = cadena_rag.invoke(pregunta)
        
        print("\n🤖 Respuesta de la IA:")
        print(respuesta)
        print("-" * 60)

except FileNotFoundError:
    print("❌ ERROR: No se encontró la carpeta de la base de datos vectorial.")
except Exception as e:
    print(f"❌ Ocurrió un error inesperado: {e}")