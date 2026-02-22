import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pymongo import MongoClient
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

dotenv_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path)

groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGODB_URL")

client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)  # 5s timeout
db = client["StudyBot"]
collection = db["users"]

app = FastAPI()

class ChatRequest(BaseModel):
    user_id: str
    question: str

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a study-focused AI assistant. Only answer educational and academic questions. Explain concepts simply for students, give examples, and maintain context using previous chat history stored in memory."),
        ("placeholder", "{history}"),
        ("user", "{question}")
    ]
)

llm = ChatGroq(api_key=groq_api_key, model="openai/gpt-oss-20b")
chain = prompt | llm


def get_history(user_id):
    try:
        chats = collection.find({"user_id": user_id}).sort("timestamp", 1)
        history = [(chat["role"], chat["message"]) for chat in chats]
        return history
    except Exception as e:
        print("Error fetching history from MongoDB:", e)
        return []

@app.get("/")
def home():
    return {"Message": "Welcome To Study-Focused AI assistant API !"}

@app.post("/chat")
def chat(request: ChatRequest):
    history = get_history(request.user_id)
    response = chain.invoke({"history": history, "question": request.question})

    collection.insert_one({
        "user_id": request.user_id,
        "role": "user",
        "message": request.question,
        "timestamp": datetime.utcnow()
    })

    collection.insert_one({
        "user_id": request.user_id,
        "role": "assistant",
        "message": response.content,
        "timestamp": datetime.utcnow()
    })

    return {"response" : response.content}
