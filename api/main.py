import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import cohere
import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.vector import Vector
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timedelta

# 1. App and the AI Setup
app = FastAPI(title="AI RAG Search Layer", description="Vector Search for Firestore")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], # Production mein sirf frontend URL dena
    allow_methods=["*"],
    allow_headers=["*"],
)
co = cohere.Client(os.getenv("COHERE_API_KEY")) # API key take from the environment 

if os.path.exists("/app/firebase_creds.json"):
    cred_path = "/app/firebase_creds.json" # Docker container ke liye
else:
    cred_path = "../firebase_creds.json"   # Tumhare local laptop/WSL ke liye
    
if not firebase_admin._apps:
    cred = credentials.Certificate(cred_path)
    firebase_admin.initialize_app(cred)
db = firestore.client()

# Request Format
class SearchQuery(BaseModel):
    query: str
    limit: int = 3 # Top 3 results by default

@app.get("/")
def health_check():
    return {"status": "Online", "message": "AI Vector Search API is ready! 🚀"}

@app.post("/search")
async def search_database(request: SearchQuery):
    try:
        # Step A: Convert User query into vector
        response = co.embed(
            texts=[request.query], 
            model="embed-english-v3.0", 
            input_type="search_query"
        )
        query_vector = response.embeddings[0]

        # Step B: Find the nearest match in the firestoree
        # Note: Replace 'ai_documents' with your actual Firestore collection name
        yesterday = datetime.now() - timedelta(hours=24)
        collection_ref = db.collection("ai_data_lake") 
        
        vector_query = collection_ref.where("processed_at", ">", yesterday).find_nearest(
            vector_field="embedding",
            query_vector=Vector(query_vector),
            distance_measure=DistanceMeasure.COSINE,
            limit=request.limit,
        )
        
        # Step C: return clean Results 
        docs = vector_query.stream()
        results = []
        for doc in docs:
            doc_data = doc.to_dict()
            # TO prevent UI crash remove massive array embeddings
            doc_data.pop("embedding", None) 
            results.append({"id": doc.id, "data": doc_data})

        return {
            "success": True, 
            "original_query": request.query, 
            "matches_found": len(results),
            "results": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
