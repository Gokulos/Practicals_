from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embedding_vector = embeddings.embed_query("Hello, how are you?")


documets = [
    "Cristiano Ronaldo is a Portuguese professional footballer who plays as a forward for Saudi Pro League club Al Nassr and captains the Portugal national team.",
    "Lionel Messi is an Argentine professional footballer who plays as a forward for Inter Miami and captains the Argentina national team.",
    "Virat Kohli is an Indian cricketer and former captain of the India national team.",
    "Sachin Tendulkar is a former Indian cricketer and one of the greatest batsmen in the history of cricket.",
    "M.S. Dhoni is a former Indian cricketer and captain of the India national team, known for his calm demeanor and finishing abilities.",
]

query = "Cristiano Ronaldo is a portuguese soccer player"

document_embeddings = embeddings.embed_documents(documets)
query_embedding = embeddings.embed_query(query)
print(cosine_similarity([query_embedding], document_embeddings))