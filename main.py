from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Extra
from typing import List, Optional, Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = None
model = None

def get_model_and_tokenizer():
    global tokenizer, model
    if tokenizer is None or model is None:
        tokenizer = AutoTokenizer.from_pretrained("./polarity-distilbert")
        model = AutoModelForSequenceClassification.from_pretrained("./polarity-distilbert")
        model.to(device)
        model.eval()
    return tokenizer, model

# Sentiment classification
def classify_sentiment(text: str):
    tokenizer, model = get_model_and_tokenizer()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()
        confidence = probs[0, pred].item()
    label = "POSITIVE" if pred == 1 else "NEGATIVE"
    return {"label": label, "score": round(confidence, 3)}



embedding_model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
chroma_client = chromadb.PersistentClient(path="chroma")
collection_name = "places_collection"

existing_collections = [c.name for c in chroma_client.list_collections()]
collection = chroma_client.get_collection(name=collection_name) if collection_name in existing_collections else chroma_client.create_collection(name=collection_name)




api_key = os.getenv("GENAI_API_KEY")
genai_client = genai.Client(api_key=api_key)
CATEGORIES = [
    "Люкс глэмпинги (премиум сегмент)",
    "Семейные гостевые дома",
    "Экотуризм",
    "Этно-туризм (юрты)",
    "Горные домики"
]

# ----------------------------
# Pydantic Models
# ----------------------------
class Review(BaseModel, extra=Extra.allow):
    originalText: Optional[dict]

class ReviewResponse(BaseModel):
    originalText: str
    sentiment: dict

class AddressDescriptorArea(BaseModel, extra=Extra.allow):
    containment: Optional[str]
    displayName: Optional[Dict[str, str]]

class AddressDescriptor(BaseModel, extra=Extra.allow):
    areas: Optional[List[AddressDescriptorArea]]

class PlaceData(BaseModel, extra=Extra.allow):
    id: Optional[str]
    displayName: Dict[str, str]
    types: Optional[List[str]] = None
    rating: Optional[float] = None
    userCountRating: Optional[int] = None
    websiteUri: Optional[str] = None
    nationalPhoneNumber: Optional[str] = None
    formattedAddress: Optional[str] = ""
    addressDescriptor: Optional[AddressDescriptor] = None

class PlaceID(BaseModel):
    id: str

class CompanyInfo(BaseModel):
    name: str
    location: str
    category: str
    types: List[str]
    rating: float
    num_ratings: int

class PaymentOptions(BaseModel):
    acceptsCashOnly: Optional[bool] = False
    acceptsCreditCards: Optional[bool] = False
    acceptsDebitCards: Optional[bool] = False

class Place(BaseModel):
    name: str
    location: str
    rating: float
    num_ratings: int
    reviews: List[Review]
    photos: Optional[List[str]] = []
    websiteUri: Optional[str] = None
    goodForChildren: Optional[bool] = False
    allowsDogs: Optional[bool] = False
    paymentOptions: Optional[PaymentOptions] = PaymentOptions()
    highlights: Optional[List[str]] = []
    category: Optional[str] = None

# ----------------------------
# Helper Functions
# ----------------------------
def extract_features(place: dict) -> str:
    parts = []
    name = place.get("displayName", {}).get("text", "")
    if name:
        parts.append(name)
    types = place.get("types", [])
    if types:
        parts.append(types[0])
    rating = place.get("rating")
    if rating is not None:
        parts.append(f"rating {rating}")
    user_count = place.get("userCountRating")
    if user_count is not None:
        parts.append(f"user_rating_count {user_count}")
    addr = place.get("addressDescriptor", {})
    areas = addr.get("areas", [])
    for area in areas:
        containment = area.get("containment")
        display_name = area.get("displayName", {}).get("text")
        if containment and display_name:
            parts.append(f"{containment} {display_name}")
    return " | ".join(parts)

def sentiment_score(reviews: List[Dict]) -> float:
    score = 0
    for r in reviews:
        if r["label"] == "positive":
            score += r["score"]
        elif r["label"] == "negative":
            score -= r["score"]
    return max(score / len(reviews), 0)

def compute_place_score(place: Dict) -> float:
    score = 0
    if place.get("photos"):
        score += min(len(place["photos"]) / 5, 5)
    if place.get("websiteUri"):
        score += 2
    if place.get("goodForChildren"):
        score += 1
    if place.get("allowsDogs"):
        score += 1
    payment = place.get("paymentOptions", {})
    if payment.get("acceptsCashOnly"):
        score += 0.5
    if payment.get("acceptsCreditCards"):
        score += 1
    if payment.get("acceptsDebitCards"):
        score += 0.5
    max_possible = 5 + 2 + 1 + 1 + 0.5 + 1 + 0.5
    return min(score / max_possible, 1)


@app.post("/classify_reviews", response_model=List[ReviewResponse])
def classify_reviews(reviews: List[Review]):
    results = []
    for review in reviews:
        text = review.originalText.get("text", "").strip() if review.originalText else ""
        sentiment = classify_sentiment(text) if text else {"label": "UNKNOWN", "score": 0.0}
        results.append({"originalText": text, "sentiment": sentiment})
    return results





@app.post("/add_places")
def add_places(places: List[PlaceData]):
    ids, metadatas, all_texts = [], [], []
    existing_ids = set(collection.get()["ids"])
    for place in places:
        if place.id in existing_ids:
            raise HTTPException(status_code=400, detail=f"Place ID {place.id} already exists")
        place_dict = place.dict()
        text = extract_features(place_dict)
        all_texts.append(text)
        types = place_dict.get("types", [])
        primary_type = types[0] if types else None
        addr = place_dict.get("addressDescriptor", {})
        areas = addr.get("areas", [])
        districts = []
        for area in areas:
            display_name = area.get("displayName", {}).get("text")
            containment = area.get("containment")
            if display_name and containment:
                districts.append(f"{containment} {display_name}")
        metadatas.append({
            "name": place_dict.get("displayName", {}).get("text", ""),
            "primaryType": primary_type,
            "rating": place_dict.get("rating"),
            "website": place_dict.get("websiteUri", ""),
            "phone": place_dict.get("nationalPhoneNumber", ""),
            "districts": ", ".join(districts),
            "formattedAddress": place_dict.get("formattedAddress", "")
        })
        ids.append(place.id)
    embeddings = embedding_model.encode(all_texts)
    collection.add(ids=ids, embeddings=embeddings.tolist(), metadatas=metadatas, documents=all_texts)
    return {"status": "success", "added": len(places), "ids": ids}


from fastapi import HTTPException

@app.post("/query_place")
def query_place(place_id: PlaceID):
    collection_name = "places_collection"
    existing_collections = [c.name for c in chroma_client.list_collections()]
    collection = chroma_client.get_collection(name=collection_name) if collection_name in existing_collections else chroma_client.create_collection(name=collection_name)

    all_ids = collection.get()["ids"]
    print(all_ids, place_id, place_id.id)
    if place_id.id not in all_ids:
        raise HTTPException(status_code=404, detail="Place ID not found")
    emb = collection.get(ids=[str(place_id.id)])["embeddings"][0]


    # Query top 4 similar places
    results = collection.query(query_embeddings=[emb], n_results=4)

    response = []
    for doc, meta, dist in zip(
        results['documents'][0], results['metadatas'][0], results['distances'][0]
    ):
        response.append({
            "name": meta.get("name", ""),
            "primaryType": meta.get("primaryType", ""),
            "rating": meta.get("rating", ""),
            "formattedAddress": meta.get("formattedAddress", ""),
            "similarity": 1.0 - dist,
            "snippet": doc
        })

    return {"query_id": place_id.id, "top_similar": response}



@app.post("/classify")
async def classify_place(place: PlaceData):
    feature_str = extract_features(place.dict())
    prompt = f"""
You are an expert travel categorizer.

Classify this location **only based on the following features**:

{feature_str}

Categories:
{CATEGORIES}

Respond **only with the category name**, nothing else.
"""
    response = genai_client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    category = response.text.strip()
    return {"features": feature_str, "classification": category}

@app.post("/generate_email_with_style")
async def generate_email_with_style(company: CompanyInfo, style: str):
    """
    Generate an email for a company in a specific style ('friendly' or 'formal').
    """
    prompt = f"""
Ты профессиональный маркетолог и sales manager. Напиши письмо в {style} стиле. Отправь мне только текст письма, без ничего лишнего.
Компания попадает в категорию: {company.category}.
Особенные характеристики: {', '.join(company.types)}.
Общий рейтинг: {company.rating} ({company.num_ratings} отзывов).

Используй шаблон:
Привет, [Название]!

Мы заметили ваш потрясающий объект рядом с [Локация].
Ваше место явно заслуживает большей аудитории туристов!

Заполни шаблон для:
Название: {company.name}
Локация: {company.location}
"""
    response = genai_client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    email_text = response.text if hasattr(response, "text") else response.output_text
    return {"email_text": email_text.strip()}



@app.post("/generate_post")
async def generate_post(company: CompanyInfo):
    prompt = f"""
Ты профессиональный маркетолог и SEO-специалист. На основе данных ниже создай привлекательное, увлекательное и информативное описание объекта для публикации на сайте mytravel.kz.
Описание должно быть от 150 до 300 слов, учитывать нишу объекта, выделять уникальные преимущества и быть готово к публикации с минимальными правками.

**Важно:** верни ответ строго в формате JSON с единственным полем "post", где содержится весь текст. Никаких дополнительных комментариев или пояснений.

Данные объекта:
- Название: {company.name}
- Локация: {company.location}
- Категория: {company.category}
- Типы размещения: {', '.join(company.types)}
- Рейтинг: {company.rating} ({company.num_ratings} отзывов)
"""
    response = genai_client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return {"post": response.output_text if hasattr(response, "output_text") else response.text}

@app.post("/score_places")
def score_places(places: List[Place]):
    max_num_ratings = max(p.num_ratings for p in places) if places else 1
    scored_places = []
    for obj in places:
        obj_dict = obj.dict()
        S_activity = sentiment_score(obj_dict["reviews"])
        S_place = compute_place_score(obj_dict)
        S_rating = obj_dict["rating"] / 5
        S_num_ratings = obj_dict["num_ratings"] / max_num_ratings
        S_popularity = 0.7 * S_rating + 0.3 * S_num_ratings
        total_score = round(0.4 * S_activity + 0.2 * S_place + 0.4 * S_popularity, 2)
        obj_dict["score"] = total_score
        scored_places.append(obj_dict)
    return {"places": scored_places}



from fastapi import Body
import random

EMAIL_STYLES = ["friendly", "formal"]

def assign_ab_style(company_name: str) -> str:
    """
    Deterministically assign a style based on company name hash.
    Ensures roughly half/half split.
    """
    return EMAIL_STYLES[hash(company_name) % 2]

def simulate_email_metrics(email_text: str) -> dict:
    """
    Simulate metrics for a generated email.
    """
    base_open = random.uniform(0.3, 0.6)
    base_click = random.uniform(0.05, 0.2)
    base_response = random.uniform(0.01, 0.1)
    
    # Style effect
    if "friendly" in email_text.lower():
        base_open += 0.05
        base_click += 0.02
    elif "formal" in email_text.lower():
        base_open -= 0.02
        base_click -= 0.01
    
    return {
        "open_rate": round(min(base_open, 1.0), 2),
        "click_rate": round(min(base_click, 1.0), 2),
        "response_rate": round(min(base_response, 1.0), 2)
    }

@app.post("/ab_test_gemini_emails")
async def ab_test_gemini_emails(companies: List[CompanyInfo] = Body(...)):
    results = []
    for company in companies:
        style = assign_ab_style(company.name)  # friendly or formal
        
        # Generate real email using Gemini
        email_response = await generate_email_with_style(company, style)
        email_text = email_response["email_text"]
        
        # Simulate metrics
        metrics = simulate_email_metrics(email_text)
        
        results.append({
            "company_name": company.name,
            "assigned_style": style,
            "email_text": email_text,
            "metrics": metrics
        })
    
    # Aggregate stats
    total = len(results)
    friendly = sum(1 for r in results if r["assigned_style"] == "friendly")
    formal = total - friendly
    avg_open_friendly = round(sum(r["metrics"]["open_rate"] for r in results if r["assigned_style"]=="friendly") / friendly, 2) if friendly else 0
    avg_open_formal = round(sum(r["metrics"]["open_rate"] for r in results if r["assigned_style"]=="formal") / formal, 2) if formal else 0
    
    return {
        "total_companies": total,
        "distribution": {"friendly": friendly, "formal": formal},
        "average_open_rate": {"friendly": avg_open_friendly, "formal": avg_open_formal},
        "results": results
    }
