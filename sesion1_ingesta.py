# sesion1_ingesta.py
# Objetivo: Extraer texto y metadatos de un archivo PDF usando LangChain

from langchain_community.document_loaders import PyPDFLoader

print("🚀 Iniciando el proceso de ingesta de datos...")

# 1. Definimos la ruta de nuestro archivo (Asegúrate de tener un PDF en la carpeta)
ruta_pdf = "documento.pdf"

# 2. Instanciamos el "Cargador" (Loader) específico para PDFs
try:
    loader = PyPDFLoader(ruta_pdf)
    
    # 3. Ejecutamos la carga. load() devuelve una lista de objetos 'Document'
    # Cada objeto representa una página del PDF
    documentos = loader.load()
    
    print(f"✅ ¡PDF cargado exitosamente!")
    print(f"📄 El documento tiene {len(documentos)} páginas.\n")
    
    # 4. Inspeccionamos el contenido de la primera página (Índice 0)
    pagina_uno = documentos[0]
    
    print("--- METADATOS DE LA PÁGINA 1 ---")
    print(pagina_uno.metadata)  # Nos dice de qué archivo viene y qué página es
    
    print("\n--- CONTENIDO EXTRAÍDO (Primeros 500 caracteres) ---")
    # Imprimimos solo un fragmento para no saturar la terminal
    print(pagina_uno.page_content[:500])
    print("...\n")

except FileNotFoundError:
    print(f"❌ ERROR: No se encontró el archivo '{ruta_pdf}'. Asegúrate de colocar un PDF en esta carpeta.")
except Exception as e:
    print(f"❌ Ocurrió un error inesperado: {e}")