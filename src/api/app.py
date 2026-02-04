"""
FastAPI Service for Restaurant Recommendations

This provides RESTful API endpoints for the hybrid recommendation system.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix
import uvicorn

# Initialize FastAPI app
app = FastAPI(
    title="Context-Aware Restaurant Recommendation API",
    description="Hybrid recommendation system combining content-based filtering, GNN embeddings, and context awareness",
    version="1.0.0"
)

# Global variables for loaded models
models = {}


class RecommendationQuery(BaseModel):
    """Request model for recommendations"""
    cuisines: str = Field(..., description="Comma-separated cuisines (e.g., 'Italian, Continental')")
    location: Optional[str] = Field(None, description="Restaurant location")
    price_category: Optional[str] = Field(None, description="Budget, Mid-range, Expensive, or Fine Dining")
    rest_type: Optional[str] = Field(None, description="Restaurant type (e.g., 'Casual Dining')")
    budget: Optional[int] = Field(None, description="Budget for two people in INR")
    time_hour: Optional[int] = Field(None, ge=0, le=23, description="Hour of day (0-23)")
    weather: Optional[str] = Field("normal", description="Weather condition: normal, rainy, hot, cold")
    top_k: Optional[int] = Field(10, ge=1, le=50, description="Number of recommendations")


class Restaurant(BaseModel):
    """Response model for a single restaurant"""
    restaurant_id: int
    name: str
    cuisines: str
    location: str
    rest_type: str
    price: float
    price_category: str
    rating: float
    votes: int
    online_order: bool
    book_table: bool
    score: float


class RecommendationResponse(BaseModel):
    """Response model for recommendations"""
    query: dict
    recommendations: List[Restaurant]
    total_candidates: int


@app.on_event("startup")
async def load_models():
    """Load all models and data on startup"""
    print("Loading models...")
    
    # Load restaurant data
    models['df'] = pd.read_csv('data/processed/restaurants_clean.csv')
    
    # Load content-based components
    with open('models/content/cuisine_vectorizer.pkl', 'rb') as f:
        models['cuisine_vectorizer'] = pickle.load(f)
    
    with open('models/content/dish_vectorizer.pkl', 'rb') as f:
        models['dish_vectorizer'] = pickle.load(f)
    
    with open('models/content/type_binarizer.pkl', 'rb') as f:
        models['type_binarizer'] = pickle.load(f)
    
    with open('models/content/location_binarizer.pkl', 'rb') as f:
        models['location_binarizer'] = pickle.load(f)
    
    with open('models/content/price_binarizer.pkl', 'rb') as f:
        models['price_binarizer'] = pickle.load(f)
    
    with open('models/content/numerical_scaler.pkl', 'rb') as f:
        models['scaler'] = pickle.load(f)
    
    with open('models/content/feature_matrix.pkl', 'rb') as f:
        models['feature_matrix'] = pickle.load(f)
    
    # Load GNN embeddings
    models['gnn_embeddings'] = np.load('models/graph/restaurant_embeddings.npy')
    
    # Compute popularity scores
    from sklearn.preprocessing import MinMaxScaler
    rating_scaler = MinMaxScaler()
    normalized_ratings = rating_scaler.fit_transform(models['df'][['rating_numeric']]).flatten()
    
    votes_scaler = MinMaxScaler()
    normalized_votes = votes_scaler.fit_transform(models['df'][['votes_log']]).flatten()
    
    models['popularity_scores'] = 0.6 * normalized_ratings + 0.4 * normalized_votes
    
    print("✅ All models loaded successfully!")


def create_query_vector(query: dict):
    """Create feature vector from query"""
    # Cuisine features
    cuisine_vec = models['cuisine_vectorizer'].transform([query.get('cuisines', '')])
    
    # Dish features (empty for query)
    dish_vec = models['dish_vectorizer'].transform([''])
    
    # Type features
    rest_type = query.get('rest_type', '')
    type_list = [t.strip() for t in rest_type.split(',')] if rest_type else []
    type_vec = csr_matrix(models['type_binarizer'].transform([type_list]))
    
    # Location features
    location = query.get('location', '')
    if location and location in models['location_binarizer'].classes_:
        location_vec = csr_matrix(models['location_binarizer'].transform([[location]]))
    else:
        location_vec = csr_matrix((1, len(models['location_binarizer'].classes_)))
    
    # Price features
    price_cat = query.get('price_category', '')
    if price_cat and price_cat in models['price_binarizer'].classes_:
        price_vec = csr_matrix(models['price_binarizer'].transform([[price_cat]]))
    else:
        price_vec = csr_matrix((1, len(models['price_binarizer'].classes_)))
    
    # Numerical features
    numerical_vec = csr_matrix(models['scaler'].transform([[3.7, 3.5, 500]]))
    
    # Service features
    service_vec = csr_matrix([[1, 0]])
    
    # Combine
    query_vector = hstack([
        cuisine_vec, dish_vec, type_vec, location_vec,
        price_vec, numerical_vec, service_vec
    ])
    
    return query_vector


def get_recommendations(query: dict, top_k: int = 10):
    """Generate hybrid recommendations"""
    df = models['df']
    
    # Step 1: Filtering
    mask = np.ones(len(df), dtype=bool)
    
    if query.get('location'):
        location_match = df['location'] == query['location']
        mask &= location_match.values
    
    if query.get('budget'):
        budget = query['budget']
        price_match = (
            (df['price_numeric'] >= budget * 0.7) &
            (df['price_numeric'] <= budget * 1.3)
        )
        mask &= price_match.values
    
    candidates = np.where(mask)[0]
    
    if len(candidates) == 0:
        candidates = np.arange(len(df))
    
    # Step 2: Content similarity
    query_vec = create_query_vector(query)
    content_similarities = cosine_similarity(query_vec, models['feature_matrix'][candidates]).flatten()
    
    # Step 3: Graph similarity
    query_cuisines = [c.strip() for c in query.get('cuisines', '').split(',') if c.strip()]
    
    matching_indices = []
    for idx in candidates:
        rest_cuisines = [c.strip() for c in df.iloc[idx]['cuisines'].split(',')]
        if any(qc in rest_cuisines for qc in query_cuisines):
            matching_indices.append(idx)
    
    if matching_indices:
        query_embedding = models['gnn_embeddings'][matching_indices].mean(axis=0, keepdims=True)
    else:
        query_embedding = models['gnn_embeddings'].mean(axis=0, keepdims=True)
    
    graph_similarities = cosine_similarity(query_embedding, models['gnn_embeddings'][candidates]).flatten()
    
    # Step 4: Combine scores
    base_scores = (
        0.40 * content_similarities +
        0.40 * graph_similarities +
        0.20 * models['popularity_scores'][candidates]
    )
    
    # Step 5: Context boosts
    final_scores = base_scores.copy()
    
    # Time and weather boosts (simplified for API)
    if query.get('time_hour') is not None or query.get('weather'):
        # Apply minimal boost for demo
        pass
    
    # Step 6: Get top-K
    top_k_indices_in_candidates = np.argsort(final_scores)[-top_k:][::-1]
    top_k_indices = candidates[top_k_indices_in_candidates]
    top_k_scores = final_scores[top_k_indices_in_candidates]
    
    # Build recommendations
    recommendations = []
    for idx, score in zip(top_k_indices, top_k_scores):
        restaurant = df.iloc[idx]
        
        rec = {
            'restaurant_id': int(idx),
            'name': restaurant['name'],
            'cuisines': restaurant['cuisines'],
            'location': restaurant['location'],
            'rest_type': restaurant['rest_type'],
            'price': float(restaurant['price_numeric']),
            'price_category': restaurant['price_category'],
            'rating': float(restaurant['rating_numeric']),
            'votes': int(restaurant['votes']),
            'online_order': bool(restaurant['online_order_binary'] == 1),
            'book_table': bool(restaurant['book_table_binary'] == 1),
            'score': float(score)
        }
        
        recommendations.append(rec)
    
    return recommendations, len(candidates)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "message": "Context-Aware Restaurant Recommendation API",
        "total_restaurants": len(models.get('df', [])),
        "version": "1.0.0"
    }


@app.post("/recommend", response_model=RecommendationResponse)
async def recommend(query: RecommendationQuery):
    """Get restaurant recommendations"""
    try:
        query_dict = query.dict()
        top_k = query_dict.pop('top_k', 10)
        
        recommendations, total_candidates = get_recommendations(query_dict, top_k)
        
        return {
            "query": query_dict,
            "recommendations": recommendations,
            "total_candidates": total_candidates
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/locations")
async def get_locations():
    """Get all available locations"""
    if 'df' not in models:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    locations = sorted(models['df']['location'].unique().tolist())
    return {"locations": locations, "count": len(locations)}


@app.get("/cuisines")
async def get_cuisines():
    """Get all available cuisines"""
    if 'df' not in models:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    # Extract unique cuisines
    all_cuisines = set()
    for cuisines in models['df']['cuisines'].dropna():
        for cuisine in cuisines.split(','):
            all_cuisines.add(cuisine.strip())
    
    return {"cuisines": sorted(all_cuisines), "count": len(all_cuisines)}


@app.get("/price_categories")
async def get_price_categories():
    """Get all price categories"""
    if 'df' not in models:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    categories = sorted(models['df']['price_category'].unique().tolist())
    return {"price_categories": categories}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
