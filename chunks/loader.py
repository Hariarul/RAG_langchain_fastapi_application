from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import pinecone
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()


openai_api_key = os.getenv("OPENAI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")
pinecone_environment = os.getenv("PINECONE_ENVIRONMENT")
pinecone_region= os.getenv("PINECONE_REGION", "us-east-1")

pc = Pinecone(api_key=pinecone_api_key)

def init_or_create_index(index_name:str, dimension:int=1536, metric:str="cosine",cloud:str="aws", pinecone_region=pinecone_region):
    existing_index = pc.list_indexes().names()

    if index_name not in existing_index:
        
        pc.create_index(
            name = index_name,
            dimension=dimension,
            metric=metric,
            spec = pinecone.ServerlessSpec(
                cloud=cloud,
                region=pinecone_region
            )
        ) 
        print(f"{index_name} has been created")  

    else:
        print(f"Using existing index{index_name}")
    return pc.Index(index_name)


index_name = input("Enter your index name here:").strip()
pinecone_index = init_or_create_index(index_name)




def load_and_chunk(file_path:str, index_name:str):
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)

    chunks = splitter.split_documents(pages)

    embedding = OpenAIEmbeddings(openai_api_key=openai_api_key)



    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embedding,
        index_name=index_name
        )
    

    print(f"{len(chunks)}")



file_path = input("Enter your path here:").strip()

file_path = file_path.replace("\\","/")

index_name = input("Enter your index name:")

load_and_chunk(file_path,index_name)

    



