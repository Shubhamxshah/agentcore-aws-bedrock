import csv 
import os 
from typing import List 
from typing_extensions import TypedDict

from langchain_core.documents import Document 
from langchain_core.tools import tool 
from langchain_text_splitters import RecursiveCharacterTextSplitter 

from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_groq import ChatGroq 
from langchain_community.vectorstores import FAISS 

from dotenv import load_dotenv 
from langchain.agents import create_agent 

_ = load_dotenv() 

def load_faq_csv(path: str) -> List[Document]: 
    docs = [] 
    with open(path, "r", encoding="utf=8") as f: 
        reader = csv.DictReader(f)
        for row in reader: 
            q = row["question"].strip()
            a = row["answer"].strip()
            docs.append(Document(page_content=f"Q: {q}\nA: {a}"))
    return docs            

docs = load_faq_csv("./lauki_qna.csv")

emb = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
chunks = splitter.split_documents(docs)
store = FAISS.from_documents(chunks, emb)

@tool 
def search_faq(query: str) -> str: 
    """Search the FAQ knowledge base for relevant information. 
    Use this tool when the user asks questions about 
    products, services or policies. 
    
    Args:
        query: The search query to find relevant FAQ entries
    
    Returns: 
        Relevant FAQ entries that might answer the question.
    """
    
    results = store.similarity_search(query, k = 3)
    
    if not results: 
        return "No relevant FAQ entries found."
    
    context = "\n\n---\n\n".join([
        f"FAQ Entry {i + 1}: \n{doc.page_content}"
        for i, doc in enumerate(results)
    ])
    
    return f"Found {len(results)} relevant FAQ entries:\n\n{context}"


 
if __name__ == "__main__":
    # result = agent.invoke({"messages": [("human", "Explain roaming activation.")]})
    # print(result['messages'][-1].content)
    print(docs[0].page_content)
