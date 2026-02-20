from fastapi import FastAPI
from pymongo import MongoClient
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = MongoClient("mongodb://localhost:27017")
db = client["electricityDB"]
collection = db["predictions"]

# ---- GLOBAL STATE (cursor index) ----
current_index = 0

@app.get("/prediction/latest")
def get_next_prediction():
    global current_index

    # total documents
    total = collection.count_documents({})
    if total == 0:
        return {"error": "No data found"}

    # fetch ONE document at current_index
    doc = (
        collection.find({}, {"_id": 0})
        .sort("_id", 1)           # fixed order
        .skip(current_index)
        .limit(1)
    )

    result = list(doc)[0]

    # move cursor forward
    current_index += 1

    # loop back to first record
    if current_index >= total:
        current_index = 0

    return result
