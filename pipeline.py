import os
from dotenv import load_dotenv
import requests
import cohere
import firebase_admin
from firebase_admin import credentials, firestore
# 1. YAHAN NAYA IMPORT ADD KIYA HAI:
from google.cloud.firestore_v1.vector import Vector 
from prefect import flow, task

load_dotenv()  # Load environment variables from .env file

COHERE_API_KEY = os.getenv("COHERE_API_KEY")

co = cohere.Client(COHERE_API_KEY)

# firebase setup
if not firebase_admin._apps:
    cred = credentials.Certificate("firebase_creds.json")
    firebase_admin.initialize_app(cred)

db = firestore.client()

@task(retries = 2, retry_delay_seconds = 10)
def fetch_raw_data():
    print("Fetching raw data from the HackerNews API...")
    response = requests.get("https://hacker-news.firebaseio.com/v0/topstories.json?print=pretty")
    top_story_ids = response.json()[:5]  # Fetch top 5 stories 
    
    posts = []
    for post_id in top_story_ids:
        post_data = requests.get(f"https://hacker-news.firebaseio.com/v0/item/{post_id}.json?print=pretty").json()

        if 'title' in post_data:
            posts.append({
                "id" : str(post_id),
                "title" : post_data['title']
            })
    return posts

# TRANSFORM TASKS : AI Embeddings
@task
def generate_embeddings(data):
    print("Generating Vector Embeddings via COHERE API...")
    titles = [item['title'] for item in data]
    
    response  = co.embed(texts = titles, model = 'embed-english-v3.0' , input_type = 'search_document')
    embeddings = response.embeddings
    for i, item in enumerate(data):
        item['embedding_vector'] = embeddings[i]
    return data

# LOAD TASKS : Cloud database storage
@task
def load_to_cloud(processed_data):
    print("Loading AI-processed data into CLoud Firestore...")
    collection_ref = db.collection('ai_data_lake')
    
    for item in processed_data:
        doc_ref = collection_ref.document(item['id'])
        doc_ref.set({
            "title": item['title'],
            # 2. YAHAN SABSE BADA CHANGE HAI (Naam badla, [:5] hataya, aur Vector() lagaya):
            "embedding": Vector(item['embedding_vector']), 
            "processed_at": firestore.SERVER_TIMESTAMP
        })
    
    print(f"Data SuccessFully loaded {len(processed_data)} records to Firebase Firestore.")


#  Orchestration Flow
@flow(name = "AI_RAG_ETL_Pipeline")
def run_pipeline():
    raw_data = fetch_raw_data()
    ai_data = generate_embeddings(raw_data)
    load_to_cloud(ai_data)
    
if __name__ == "__main__":
    import os
    os.environ["PREFECT_API_URL"] = "" 
    os.environ["PREFECT_API_SERVICES_TELEMETRY_ENABLED"] = "false"
    
    # Flow ko bina server ke run karo
    run_pipeline()