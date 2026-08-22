import os
from dotenv import load_dotenv

# PyPDFLoader: Responsável por abrir o arquivo PDF e ler o texto contido nele.
from langchain_community.document_loaders import PyPDFLoader

# RecursiveCharacterTextSplitter: O algoritmo que vai dividir o texto grande em partes menores.
from langchain.text_splitter import RecursiveCharacterTextSplitter

# GoogleGenerativeAIEmbeddings: Transforma o nosso texto em vetores (números) usando a IA do Google.
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# ChatGoogleGenerativeAI: O modelo de linguagem do Gemini que vai formular as respostas.
from langchain_google_genai import ChatGoogleGenerativeAI

# FAISS: Nossa estrutura de dados especializada (Vector Store) para buscas rápidas.
from langchain_community.vectorstores import FAISS

# Ferramentas do Langchain para juntar (encadear) a busca no banco de dados com a pergunta à IA.
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Carrega as variáveis de ambiente (como senhas e chaves de API) de um arquivo .env oculto.
# Isso é uma boa prática de segurança de software! Nunca coloque chaves de API direto no código.
load_dotenv()

# Pegando a chave da API do Google da variável de ambiente
google_api_key = os.getenv("GOOGLE_API_KEY")

def criar_banco_vetorial(caminho_pdf):
    """
    Esta função lê um PDF, quebra em partes e salva em um banco de dados vetorial.
    """
    print(f"Lendo o documento: {caminho_pdf}...")
    
    # 1. Extração: Carrega o PDF na memória.
    loader = PyPDFLoader(caminho_pdf)
    documentos = loader.load()
    
    # 2. Divisão (Chunking): Vamos configurar o algoritmo de divisão de texto.
    # chunk_size=1000: Cada pedaço terá até 1000 caracteres.
    # chunk_overlap=200: Deixa 200 caracteres sobrepostos entre um pedaço e outro. 
    # Isso evita que uma frase importante seja cortada no meio, perdendo o contexto.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documentos)
    
    print(f"Documento dividido em {len(chunks)} partes (chunks).")

    # 3. Vetorização: Instanciando o modelo de embeddings do Google
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # 4. Armazenamento: Criando o banco de dados vetorial FAISS usando os chunks e o modelo de embedding.
    print("Gerando vetores e construindo o banco de dados em memória...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    return vector_store

def configurar_agente_ia(vector_store):
    """
    Esta função configura o cérebro (Gemini) e conecta ele ao nosso banco de dados.
    """
    # Instancia o modelo LLM do Gemini (gemini-pro). 
    # O parâmetro temperature=0.3 define o nível de criatividade (0 é muito exato, 1 é muito criativo).
    # Como queremos respostas baseadas no PDF, usamos uma temperatura mais baixa.
    llm = ChatGoogleGenerativeAI(model="gemini-3.7-flash", temperature=0.3)
    
    # Criando o Prompt (Instruções do Sistema). 
    # Dizemos ao modelo como ele deve se comportar usando um template.
    template = """
    Você é um assistente prestativo, especialista em análise de documentos.
    Responda à pergunta do usuário baseando-se EXCLUSIVAMENTE no contexto fornecido abaixo.
    Se a resposta não estiver no contexto, diga simplesmente "Desculpe, não encontrei essa informação no documento fornecido." Não invente informações.
    
    Contexto:
    {context}
    
    Pergunta:
    {input}
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    # Cria uma 'chain' (corrente) que injeta os documentos encontrados dentro da variável {context} do prompt.
    document_chain = create_stuff_documents_chain(llm, prompt)
    
    # Cria a ferramenta de busca (retriever). Ela pega o vector_store e o transforma em uma ferramenta de pesquisa.
    retriever = vector_store.as_retriever()
    
    # Finalmente, criamos a chain principal que junta a busca com o modelo LLM.
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    return retrieval_chain

def main():
    # Caminho do PDF (Você deve ter um arquivo chamado 'exemplo.pdf' na mesma pasta deste script)
    caminho_arquivo = "exemplo.pdf"
    
    try:
        # Passo 1 e 2 da Arquitetura RAG (Ler, Processar e Armazenar)
        vector_store = criar_banco_vetorial(caminho_arquivo)
        
        # Passo 3 da Arquitetura RAG (Configurar o Agente)
        agente = configurar_agente_ia(vector_store)
        
        print("\n--- Agente de IA Inicializado! ---")
        print("Digite 'sair' para encerrar a conversa.")
        
        # Loop de interação com o usuário
        while True:
            pergunta = input("\nFaça uma pergunta sobre o PDF: ")
            
            if pergunta.lower() == 'sair':
                print("Encerrando o agente. Até mais!")
                break
                
            # Executando a requisição. O LangChain faz todo o trabalho duro de:
            # Pegar a pergunta -> Vetorizar -> Buscar no FAISS -> Montar o Prompt -> Enviar pro Gemini -> Devolver a resposta
            print("Pensando...")
            resposta = agente.invoke({"input": pergunta})
            
            print("\nResposta da IA:")
            print(resposta["answer"])
            
    except Exception as e:
        print(f"\nOcorreu um erro ao processar o projeto: {e}")
        print("Dica: Verifique se o arquivo 'exemplo.pdf' existe, se as bibliotecas estão instaladas e se sua GOOGLE_API_KEY está correta.")

# Ponto de entrada padrão em scripts Python.
if __name__ == "__main__":
    main()