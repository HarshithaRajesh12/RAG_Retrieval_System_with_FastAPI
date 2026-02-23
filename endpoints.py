from fastapi import FastAPI
from pydantic import BaseModel
from app import retrieve_relevant_resources, pages_and_chunks   # ✅ import directly

app = FastAPI(title="RAG API")

class QueryRequest(BaseModel):
    query: str   # user sends only the query

@app.post("/query")
async def query_rag(req: QueryRequest):
    scores, indices = retrieve_relevant_resources(req.query, n_resources_to_return=5)
    results = [pages_and_chunks[idx]["sentence_chunk"] for idx in indices]
    return {"results": results}
