# Context-Aware Restaurant Recommendation Engine

A sophisticated restaurant recommendation system using content-based filtering, Graph Neural Networks, and context-awareness built on the Zomato dataset.

## Project Overview

This system recommends restaurants based on:
- **Content similarity** (cuisines, dishes, location, type, price)
- **Graph relationships** (GNN on restaurant-cuisine-location graph)
- **Popularity signals** (ratings and votes)
- **Real-time context** (time, weather, location, budget)

**Key Feature:** Query-based recommendations - no user history needed!

## Dataset

- **Source:** Zomato Restaurant Data
- **Size:** 51,717 restaurants
- **Features:** Cuisines, locations, ratings, prices, dishes, types, etc.
- **Location:** `data/zomato2.csv`

## System Architecture

```
User Query (cuisine, budget, location, time, weather)
    ↓
Content-Based Filtering (40%) → TF-IDF similarity
    ↓
GNN Restaurant Graph (40%) → Heterogeneous graph embeddings
    ↓
Popularity Scoring (20%) → Ratings + votes
    ↓
Context Filtering → Time/weather/location boosts
    ↓
Top-K Recommendations with explanations
```

## Project Structure

```
Context-Aware-Restaurant-Recommendation-Engine/
├── data/
│   ├── zomato2.csv                    # Raw dataset
│   └── processed/
│       ├── restaurants_clean.csv       # Cleaned data
│       └── graph_data.pkl              # Graph structure
│
├── notebooks/                          # Jupyter notebooks
│   ├── 01_data_preprocessing.ipynb    # Clean data 
│   ├── 02_content_model.ipynb         # Content features 
│   ├── 03_graph_construction.ipynb    # Build graph 
│   ├── 04_gnn_training.ipynb          # Train GNN 
│   └── 05_hybrid_system.ipynb         # Hybrid system 
│
├── models/                             # Saved models
│   ├── content/                       # TF-IDF, vectorizers (.pkl)
│   ├── graph/                         # GNN model (.pt) and embeddings (.npy)
│   └── hybrid/                        # Combined system
│
├── src/
│   ├── api/
│   │   └── app.py                     # FastAPI service
│   └── ui/
│       └── streamlit_app.py           # Streamlit UI
│
├── start_api.sh                       # API startup script
├── start_ui.sh                        # UI startup script
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Notebooks (Already Done! )

All notebooks have been executed successfully and models are trained.

---

## Running the Application

### Option 1: Streamlit UI (Recommended!)

```bash
# Start the UI
./start_ui.sh

#Or manually:
streamlit run src/ui/streamlit_app.py
```

Access at: **http://localhost:8501**

### Option 2: FastAPI Server

```bash
# Start the API
./start_api.sh

# Or manually:
python -m uvicorn src.api.app:app --reload
```

Access at: **http://localhost:8000**  
API Docs: **http://localhost:8000/docs**

---

## API Usage

### Get Recommendations

```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "cuisines": "Italian, Continental",
    "location": "Koramangala 5th Block",
    "budget": 1000,
    "time_hour": 20,
    "weather": "normal",
    "top_k": 10
  }'
```

### Get Locations

```bash
curl http://localhost:8000/locations
```

### Get Cuisines

```bash
curl http://localhost:8000/cuisines
```

---

## Model Architecture

### Hybrid Recommendation System (40% + 40% + 20%)

#### 1. Content-Based Filtering (40%)
- **TF-IDF Features:** Cuisines (~200) + Dishes (~300)
- **Multi-Hot Encodings:** Restaurant types, locations, price categories
- **Numerical Features:** Ratings, log(votes), prices (standardized)
- **Similarity:** Cosine similarity with k-NN index

#### 2. Graph Neural Network (40%)
- **Architecture:** 2-layer GCN with batch normalization
- **Nodes:** 51,717 restaurants + cuisines + locations + price tiers + types
- **Edges:** 6 types (restaurant-cuisine, restaurant-location, restaurant-restaurant, etc.)
- **Embeddings:** 128-dimensional learned vectors
- **Training:** Rating prediction task (MAE ~0.39 stars)

#### 3. Popularity Scoring (20%)
- **Formula:** 60% normalized ratings + 40% normalized log(votes)

### Context-Aware Filtering

- **Time:** Different boosts for different restaurant types at different times
- **Weather:** Rainy → comfort food, Hot → ice cream/beverages, Cold → warm cuisines
- **Location:** Hard filtering by location
- **Budget:** ±30% price tolerance

---

## Performance Metrics

### GNN Model
- **Validation MAE:** 0.39 stars
- **R² Score:** 0.65
- **Accuracy (±0.5 stars):** ~80%

### Content Model
- **Total Features:** ~700
- **Sparsity:** 95%
- **Query Time:** <100ms

---

## Features

**Query-Based:** No user history required  
**Multi-Cuisine Search:** Smart matching across cuisines  
**Context-Aware:** Time, weather, location, budget filtering  
**Hybrid Scoring:** Content + Graph + Popularity  
**Fast Search:** k-NN indexing for similarity  
**RESTful API:** Auto-generated docs  
**Interactive UI:** Real-time filtering  

---

## Example Usage

### Streamlit UI

1. Select cuisines from dropdown
2. Choose location, price range, budget
3. Set time and weather context
4. Click "Find Restaurants"
5. Get top recommendations with match scores!

### Python API

```python
import requests

query = {
    "cuisines": "North Indian, Mughlai",
    "location": "BTM",
    "budget": 400,
    "time_hour": 13,
    "weather": "rainy",
    "top_k": 10
}

response = requests.post(
    "http://localhost:8000/recommend",
    json=query
)

recommendations = response.json()["recommendations"]
```

---

## Technologies

- **Data:** Pandas, NumPy
- **ML:** Scikit-learn, PyTorch, PyTorch Geometric
- **API:** FastAPI, Uvicorn
- **UI:** Streamlit
- **Viz:** Matplotlib, Seaborn

---

## Project Status

Data preprocessing  
Content-based model  
Graph construction  
GNN training  
Hybrid system  
FastAPI service  
Streamlit UI  

**All components complete and ready to use!**

---

## Contributing

Contributions welcome! Areas for improvement:
- Add collaborative filtering
- Implement attention mechanisms
- Add real-time GPS filtering
- Integrate weather APIs
- A/B testing framework

---


**Built with ❤️ for food lovers and ML enthusiasts!**
