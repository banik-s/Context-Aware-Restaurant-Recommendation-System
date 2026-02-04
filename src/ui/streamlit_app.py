"""
Streamlit UI for Restaurant Recommendations

Interactive web interface for the recommendation system.
"""

import streamlit as st
import requests
import pandas as pd
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix

# Page config
st.set_page_config(
    page_title="Restaurant Recommender",
    page_icon="🍽️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    padding: 2rem;
}
.stButton>button {
    width: 100%;
    background-color: #FF6B6B;
    color: white;
    font-weight: bold;
    border-radius: 10px;
    padding: 0.75rem;
}
.stButton>button:hover {
    background-color: #FF5252;
}
.restaurant-card {
    padding: 1.5rem;
    border-radius: 10px;
    background-color: #f8f9fa;
    margin-bottom: 1rem;
    border-left: 4px solid #FF6B6B;
}
.metric-value {
    font-size: 2rem;
    font-weight: bold;
    color: #FF6B6B;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load all models"""
    try:
        # Load data
        df = pd.read_csv('data/processed/restaurants_clean.csv')
        
        # Load vectorizers
        with open('models/content/cuisine_vectorizer.pkl', 'rb') as f:
            cuisine_vectorizer = pickle.load(f)
        
        with open('models/content/dish_vectorizer.pkl', 'rb') as f:
            dish_vectorizer = pickle.load(f)
        
        with open('models/content/type_binarizer.pkl', 'rb') as f:
            type_binarizer = pickle.load(f)
        
        with open('models/content/location_binarizer.pkl', 'rb') as f:
            location_binarizer = pickle.load(f)
        
        with open('models/content/price_binarizer.pkl', 'rb') as f:
            price_binarizer = pickle.load(f)
        
        with open('models/content/numerical_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('models/content/feature_matrix.pkl', 'rb') as f:
            feature_matrix = pickle.load(f)
        
        # Load embeddings
        gnn_embeddings = np.load('models/graph/restaurant_embeddings.npy')
        
        # Popularity scores
        from sklearn.preprocessing import MinMaxScaler
        rating_scaler = MinMaxScaler()
        normalized_ratings = rating_scaler.fit_transform(df[['rating_numeric']]).flatten()
        
        votes_scaler = MinMaxScaler()
        normalized_votes = votes_scaler.fit_transform(df[['votes_log']]).flatten()
        
        popularity_scores = 0.6 * normalized_ratings + 0.4 * normalized_votes
        
        return {
            'df': df,
            'cuisine_vectorizer': cuisine_vectorizer,
            'dish_vectorizer': dish_vectorizer,
            'type_binarizer': type_binarizer,
            'location_binarizer': location_binarizer,
            'price_binarizer': price_binarizer,
            'scaler': scaler,
            'feature_matrix': feature_matrix,
            'gnn_embeddings': gnn_embeddings,
            'popularity_scores': popularity_scores
        }
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None


def create_query_vector(query, models):
    """Create query vector"""
    cuisine_vec = models['cuisine_vectorizer'].transform([query.get('cuisines', '')])
    dish_vec = models['dish_vectorizer'].transform([''])
    
    rest_type = query.get('rest_type', '')
    type_list = [t.strip() for t in rest_type.split(',')] if rest_type else []
    type_vec = csr_matrix(models['type_binarizer'].transform([type_list]))
    
    location = query.get('location', '')
    if location and location in models['location_binarizer'].classes_:
        location_vec = csr_matrix(models['location_binarizer'].transform([[location]]))
    else:
        location_vec = csr_matrix((1, len(models['location_binarizer'].classes_)))
    
    price_cat = query.get('price_category', '')
    if price_cat and price_cat in models['price_binarizer'].classes_:
        price_vec = csr_matrix(models['price_binarizer'].transform([[price_cat]]))
    else:
        price_vec = csr_matrix((1, len(models['price_binarizer'].classes_)))
    
    numerical_vec = csr_matrix(models['scaler'].transform([[3.7, 3.5, 500]]))
    service_vec = csr_matrix([[1, 0]])
    
    query_vector = hstack([
        cuisine_vec, dish_vec, type_vec, location_vec,
        price_vec, numerical_vec, service_vec
    ])
    
    return query_vector


def get_recommendations(query, models, top_k=10):
    """Get recommendations"""
    df = models['df']
    
    # Filtering
    mask = np.ones(len(df), dtype=bool)
    
    if query.get('location'):
        mask &= (df['location'] == query['location']).values
    
    if query.get('budget'):
        budget = query['budget']
        mask &= ((df['price_numeric'] >= budget * 0.7) & (df['price_numeric'] <= budget * 1.3)).values
    
    candidates = np.where(mask)[0]
    
    if len(candidates) == 0:
        candidates = np.arange(len(df))
    
    # Content similarity
    query_vec = create_query_vector(query, models)
    content_similarities = cosine_similarity(query_vec, models['feature_matrix'][candidates]).flatten()
    
    # Graph similarity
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
    
    # Combine scores
    final_scores = (
        0.40 * content_similarities +
        0.40 * graph_similarities +
        0.20 * models['popularity_scores'][candidates]
    )
    
    # Get top-K
    top_k_indices = candidates[np.argsort(final_scores)[-top_k:][::-1]]
    top_k_scores = final_scores[np.argsort(final_scores)[-top_k:][::-1]]
    
    results = []
    for idx, score in zip(top_k_indices, top_k_scores):
        restaurant = df.iloc[idx]
        results.append({
            'name': restaurant['name'],
            'cuisines': restaurant['cuisines'],
            'location': restaurant['location'],
            'rest_type': restaurant['rest_type'],
            'price': restaurant['price_numeric'],
            'price_category': restaurant['price_category'],
            'rating': restaurant['rating_numeric'],
            'votes': restaurant['votes'],
            'online_order': restaurant['online_order_binary'] == 1,
            'book_table': restaurant['book_table_binary'] == 1,
            'score': score
        })
    
    return results


def main():
    """Main app"""
    # Header
    st.title("Context-Aware Restaurant Recommender")
    st.markdown("### Discover the perfect restaurant for any occasion!")
    
    # Load models
    with st.spinner("Loading models..."):
        models = load_models()
    
    if models is None:
        st.error("Failed to load models. Please check the file paths.")
        return
    
    st.success("Models loaded successfully!")
    
    # Sidebar
    st.sidebar.header("Search Preferences")
    
    # Extract options
    df = models['df']
    locations = sorted(df['location'].unique())
    
    all_cuisines = set()
    for cuisines in df['cuisines'].dropna():
        for cuisine in cuisines.split(','):
            all_cuisines.add(cuisine.strip())
    cuisines_list = sorted(all_cuisines)
    
    price_categories = sorted(df['price_category'].unique())
    
    # Input fields
    selected_cuisines = st.sidebar.multiselect(
        "Cuisines",
        cuisines_list,
        default=['North Indian', 'Chinese']
    )
    
    location = st.sidebar.selectbox(
        "Location",
        ['Any'] + locations
    )
    
    price_category = st.sidebar.selectbox(
        "Price Category",
        ['Any'] + price_categories
    )
    
    budget = st.sidebar.slider(
        "Budget for Two (₹)",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100
    )
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Context")
    
    time_hour = st.sidebar.slider(
        "Time of Day",
        min_value=0,
        max_value=23,
        value=20,
        help="Hour in 24-hour format"
    )
    
    weather = st.sidebar.selectbox(
        "Weather",
        ['normal', 'rainy', 'hot', 'cold']
    )
    
    top_k = st.sidebar.slider(
        "Number of Results",
        min_value=5,
        max_value=20,
        value=10
    )
    
    # Search button
    if st.sidebar.button("Find Restaurants"):
        # Build query
        query = {
            'cuisines': ', '.join(selected_cuisines),
            'location': location if location != 'Any' else None,
            'price_category': price_category if price_category != 'Any' else None,
            'budget': budget,
            'time_hour': time_hour,
            'weather': weather
        }
        
        # Get recommendations
        with st.spinner("Finding best restaurants..."):
            recommendations = get_recommendations(query, models, top_k)
        
        # Display results
        st.subheader(f"Top {len(recommendations)} Recommendations")
        
        for i, rec in enumerate(recommendations, 1):
            with st.container():
                col1, col2, col3, col4 = st.columns([3, 2, 2, 1])
                
                with col1:
                    st.markdown(f"### {i}. {rec['name']}")
                    st.markdown(f"**{rec['cuisines']}**")
                    st.caption(f"{rec['rest_type']} • {rec['location']}")
                
                with col2:
                    st.metric("Rating", f"{rec['rating']:.1f}/5.0")
                    st.caption(f"{rec['votes']:,} votes")
                
                with col3:
                    st.metric("Price", f"₹{rec['price']:.0f}")
                    st.caption(rec['price_category'])
                
                with col4:
                    st.metric("Match", f"{rec['score']*100:.0f}%")
                
                # Additional info
                col5, col6 = st.columns(2)
                with col5:
                    if rec['online_order']:
                        st.success("Online Order")
                with col6:
                    if rec['book_table']:
                        st.info("Table Booking")
                
                st.markdown("---")
    
    # Stats
    st.sidebar.markdown("---")
    st.sidebar.subheader("Dataset Stats")
    st.sidebar.metric("Total Restaurants", f"{len(df):,}")
    st.sidebar.metric("Locations", f"{df['location'].nunique()}")
    st.sidebar.metric("Cuisines", f"{len(cuisines_list)}")


if __name__ == "__main__":
    main()
