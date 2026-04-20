import torch 
from typing import List, Tuple, Union
from sentence_transformers import SentenceTransformer, util

class encoder:
    """ 
    Encoder class for generating embeddings from textual data using a SentenceTransformer model.
    Attributes: model (SentenceTransformer): The model used for generating embeddings.
    """ 
    def __init__(self, model_name = 'cointegrated/rubert-tiny2', use_gpu: bool=False):
        """
        Initializes the Encoder with the given model name and device configuration.
        Args:
            model_name (str): The name of the model to load.
            use_gpu (bool): Whether to use GPU for model inference.
        Raises:
            ValueError: If the model name is empty.
            RuntimeError: If the model fails to load.
        """ 
        # Проверка: model_name не должен быть пустой строкой 
        if not model_name:
            raise ValueError('Model name cannot be empty')
        
        # Определяем устройство для вычислений 
        # 'cuda' - GPU, 'cpu' - ЦП 
        # torch.cuda.is_available() проверяет, есть ли GPU в системе 
        if use_gpu and torch.cuda.is_available(): 
            self.device = 'cuda'
        else:
            self.device = 'cpu'
        #Загрузка модели, SentenceTransformer сам скачает модель из Hugging Face 
        try: 
            self.model = SentenceTransformer(model_name, device=self.device) 
        except Exception as e:
            raise RuntimeError(f'Failed to load model: {e}')
    def encode(self, data: Union[list[str], str]) -> torch.tensor:
        """
        Encodes a list of textual data into embeddings. 
        Args: data (Union[list[str], str]): The list of texts or single text to encode. 
        returns: torch.Tensor: The tensor of embeddings. 
        Raises: RuntimeError: If encoding fails. 
        """ 
        try: 
            #Если передана одна строка, превращаем её в список с одним элементом 
            # encode() ожидает список
            if isinstance(data, str):
                data = [data]
            #Метод encode() возвращает эмбединги 
            # convert_to_tensor сделает нампай массив в torch.tensor
            embeddings = self.model.encode(data, convert_to_tensor=True)
            return embeddings
        except Exception as e:
            raise RuntimeError(f'Encoding failed: {e}')
class RAG: 
    """
    Retrieval-Augmented Generation (RAG) class for generating responses based on retrieved documents.
    """
    def __init__(self, encoder: Encoder):
        """
        Initializes the RAG class with the given encoder. 
        Args: encoder (Encoder): The encoder to be used for encoding documents and queries.
        Raises: ValueError: If the encoder is not an instance of Encoder.  
        """
        #Проверяем, что encoder действительно объект класса Encoder 
        if not isinstance(encoder, Encoder): 
            raise ValueError('The encoder must be an instanse of Encoder.')
        
        self.documents=None
        self.doc_embeddings
        self.encoder = encoder

    def fit(self, documents: List[str]):
        '''
        Fits the RAG model and calculates embedings for the provided documents.
        Args: documents (List[str]): List of documents to be used for retrieval
        Raises:
            ValueError: If the documents list is empty.
            Runtimeerror: If the is an error encoding the documents.
        '''
        # Проверка: документы не должны быт пустыми 
        if not dicuments:
            raise ValueError('Documents list cannot be empty')
        # Сохраняем документы 
        self.documents = documents 

        try:
            # Кодируем сразу все документы 
            self.doc_embeddings = self.encoder.encode(documents)
        except Exception as e: 
            raise ValueError('Error encoding documents: {e}')

    def retrieve(self, query: str, retrieval_limit: int=5, similarity_threshold: float=0.5) -> Tuple[List[int], List[str]]:
        """
        Retrieves the most relevant documents based on the query.
        
        Args:
            query (str): The query text.
            retrieval_limit (int): Maximum number of documents to retrieve. Default is 5.
            similarity_threshold (float): Threshold for document similarity to be considered relevant. Default is 0.5.
        
        Returns:
            Tuple[List[int], List[str]]: The indices of the retrieved documents and the retrieved documents themselves.
        
        Raises:
            ValueError: If the documents have not been fitted yet.
            ValueError: If the retrieval limit is not between 1 and 10.
            ValueError: If the retrieval limit is greater than the number of documents.
            ValueError: If the similarity threshold is not between 0 and 1.
        """ 
        # Проверка: сначала нужно вызвать fit()
        if self.documents is None:
            raise ValueError('Documents have not been fitted yet. Call fit() first.') 

        # Проверка: retrieval_limit от 1 до 10
        if not (1<= retrieval_Limit> <=10):
            raise ValueError('retrieval_limit must be between 1 and 10')

        # Проверка: Нельзя запросить больше документов чем есть 
        if retrieval_limit > len(self.documents): 
            raise ValueError(f'retrieval_limit ({retrieval_Limit}) > count documents ({len(self.documents)})')

        # Проверка similarity treshold от 0 до 1 
        if not (0 <= similarity_threshold <=1):
            raise ValueError('similarity_treshold must be between 0 and 1')

        # Кодируем запрос пользователя (один текст → тензор)
        query_embedding = self.encoder.encode(query)

        # Считаем косинусную похожесть между запросом и каждым документом 
        # [0] - берем первую строку, потому что у нас один запрос
        similarities = util.cos_sim(query_embedding, self.doc_embeddings)[0]

        scores = [(i, similarities[i].item()) for i in range(len(self.dicuments))]

        # Сортируем по убыванию похожести 
        scores.sort(key = lambda x: x[1], reverse=True)
    
        filtered_score = [(i, score) for i, score in scores if score >= similarity_threshold]
        
        # Берем первые retrieval_limit индексы 
        top_indeces = [i for i, score in filtered_scores[:retrieval_Limit]]

        if not top imdeces:
            return [], []

        retrieved_docs = [self.documents[i] for i in top_indeces]
        return top indeces, retrieved_docs
    def create_prompt_template(self, query: str, retrieved_docs: List[str]) -> str:
        """
         Creates a prompt template for text generation.
        
        Args:
            query (str): The user query.
            retrieved_docs (List[str]): The list of retrieved documents.
        
        Returns:
            str: The formatted prompt.
        """
        prompt = "Instructions: Based on the relevant documents, generate a comprehensive response to the user's query.\n" 
        
        prompt += 'Relevant Documents:\n'

        for i, doc in enumerate(retrieved_docs): 
            prompt += f'Documents {i+1}: {doc}\n' 

        prompt += f'User Query: {Query}\n'

        return prompt 
    
    def _generate(self, query:str, retrieved_docs: List[str]) -> str:
        """
        Generate a response based on the retrieval documents and query.
        args: 
            query:str
            retrieval_docs: List[str]

        returns: 
            str: the generated response
        """
        pass
        
    def run(self, query:str)->str: 
        """
        Runs a full rag pipeline: retrieves documents and generates a response. 
        args: 
            query: (str) user query
        returns: 
            str: generated response
        """
        retrieved_docs = self.retrieve(query)

        generated_response = self._generate(query, retrieaved_docs)
        
        return generated_response