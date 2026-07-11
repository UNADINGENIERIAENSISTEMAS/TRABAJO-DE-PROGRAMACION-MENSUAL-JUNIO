# sesion1.1_ingesta.py
# Objetivo: Cargar un PDF y chatear con él usando Ollama local con la sintaxis moderna de LangChain

from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

print("🚀 1. Iniciando la lectura del PDF...")

# 1. Cargamos el PDF
ruta_pdf = "documento.pdf"

try:
    loader = PyPDFLoader(ruta_pdf)
    documentos = loader.load()
    print(f"✅ ¡PDF '{ruta_pdf}' cargado! ({len(documentos)} páginas leídas).\n")
    
    # 2. Conectamos con el "Cerebro" (nuestro modelo local)
    print("🧠 2. Despertando a Llama 3.2 en Ollama...")
    llm = OllamaLLM(model="llama3.2")
    
    # 3. Le damos instrucciones estrictas a la IA
    prompt = ChatPromptTemplate.from_template("""
Eres un asistente de la UNTC. Responde a la pregunta del usuario basándote ÚNICAMENTE en el texto del documento.
Si la respuesta no está en el documento, di "No tengo esa información".

DOCUMENTO:
{context}

PREGUNTA DEL USUARIO:
{input}
""")

    # 4. Construimos la cadena moderna usando LCEL (sustituye a la antigua create_stuff_documents_chain)
    chain = prompt | llm | StrOutputParser()

    # 5. ¡Hacemos que el usuario interactúe!
    print("-" * 50)
    pregunta_usuario = input("🙋‍♂️ Escribe tu pregunta sobre el reglamento: ")

    print("\n🤖 IA procesando el documento y pensando su respuesta...")

    # Le pasamos a la cadena moderna los 'documentos' extraídos y el 'input' del usuario
    respuesta = chain.invoke({
        "context": documentos,
        "input": pregunta_usuario
    })

    # 6. Imprimimos el resultado en pantalla
    print("\n--- RESPUESTA DE LA IA ---")
    print(respuesta)
    print("-" * 50)

except FileNotFoundError:
    print(f"❌ ERROR: No se encontró el archivo '{ruta_pdf}'. Asegúrate de colocar un PDF en esta carpeta.")
except Exception as e:
    print(f"❌ Ocurrió un error inesperado: {e}")