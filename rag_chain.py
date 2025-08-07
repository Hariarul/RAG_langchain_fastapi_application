from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain import hub
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.runnables import RunnablePassthrough
import os

load_dotenv()






def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def retriever_docs(user_input:str):

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.5)

    embedding = OpenAIEmbeddings(model='text-embedding-3-small')

    retrieval_qa_chat = hub.pull("langchain-ai/retrieval-qa-chat")

    index_name = os.getenv("INDEX_NAME")
    
    vectorstore = PineconeVectorStore(index_name=index_name,embedding=embedding)

    combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat)

    retrieval_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain=combine_docs_chain)

    result = retrieval_chain.invoke({"input":user_input})

    res = result['answer']

    return res




if __name__ == "__main__":
    
    user_input = input("Ask anything about the given document:")
    res = retriever_docs(user_input)
  
