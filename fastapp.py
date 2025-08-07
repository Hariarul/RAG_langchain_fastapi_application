from fastapi import FastAPI, HTTPException
from rag_chain import retriever_docs
from pydantic import BaseModel


app = FastAPI()

class AnswerResponse(BaseModel):
    answer: str
   

    
@app.get("/qa-forus/{user_input}", response_model=AnswerResponse)
def my_question(user_input: str):
    res = retriever_docs(user_input)

    if res is None:
        raise HTTPException(status_code=404, detail="No answer could be generated.")

    return AnswerResponse(answer=res)

