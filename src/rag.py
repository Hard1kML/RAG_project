from typing import List, Any
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.readers.web import SimpleWebPageReader

class RAG:
    def __init__(self, urls: List[str], **kwargs: Any) -> None:
        self.model = kwargs.get("model", "mistral")
        self.temperature = kwargs.get("temperature", 0.1)
        self.chunk_size = kwargs.get("chunk_size", 512)
        self.chunk_overlap = kwargs.get("chunk_overlap", 64)
        self.similarity_top_k = kwargs.get("similarity_top_k", 5)

        # Настройки
        Settings.llm = Ollama(
            model=self.model,
            temperature=self.temperature,
            request_timeout=120.0
        )
        
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-small-en-v1.5"
        )
        
        Settings.chunk_size = self.chunk_size
        Settings.chunk_overlap = self.chunk_overlap

        # Загрузка документов
        print("Загрузка документов...")
        reader = SimpleWebPageReader(html_to_text=True)
        self.documents = reader.load_data(urls)
        
        # Создание индекса
        print("Создание индекса...")
        self.index = VectorStoreIndex.from_documents(self.documents)
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=self.similarity_top_k
        )
        
        print("Готово!")

    def __call__(self, query: str) -> str:
        response = self.query_engine.query(query)
        return str(response)


if __name__ == "__main__":
    urls = [
        "https://en.wikipedia.org/wiki/Python_(programming_language)",
        "https://en.wikipedia.org/wiki/C%2B%2B",
        "https://en.wikipedia.org/wiki/Rust_(programming_language)",
    ]
    
    print("Инициализация RAG системы...")
    rag = RAG(urls)

    print("\n" + "="*60)
    response = rag("Which programming language is faster: Python, C++ or Rust?")
    print(f"Ответ: {response}")
    print("="*60)