#!/usr/bin/env python3
"""
Benchmark the hybrid recommendation system to measure query latency.
"""
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

print("Loading models...")
load_start = time.time()

# Load all components
df = pd.read_csv('data/processed/restaurants_clean.csv')
gnn_embeddings = np.load('models/graph/restaurant_embeddings.npy')

# Load popularity scores
from sklearn.preprocessing import MinMaxScaler
rating_scaler = MinMaxScaler()
normalized_ratings = rating_scaler.fit_transform(df[['rating_numeric']]).flatten()
votes_scaler = MinMaxScaler()
normalized_votes = votes_scaler.fit_transform(df[['votes_log']]).flatten()
popularity_scores = 0.6 * normalized_ratings + 0.4 * normalized_votes

load_time = time.time() - load_start
print(f"Model loading time: {load_time:.3f}s")

# Test queries
test_queries = [
    {'location': 'Koramangala 5th Block', 'budget': 1000},
    {'location': 'BTM', 'budget': 400},
    {'location': 'Indiranagar', 'budget': 600},
    {'location': 'Whitefield', 'budget': 800},
    {'location': 'Jayanagar', 'budget': 500},
]

print("\nRunning latency benchmark (Cold Start)...")
print("="*70)

latencies = []

for i, query in enumerate(test_queries):
    start = time.time()
    
    # Filter by location
    location_match = df['location'] == query['location']
    
    # Filter by budget
    budget = query.get('budget', 1000)
    price_match = (
        (df['price_numeric'] >= budget * 0.7) &
        (df['price_numeric'] <= budget * 1.3)
    )
    
    # Combine filters
    mask = location_match & price_match
    candidates = np.where(mask)[0]
    
    if len(candidates) > 0:
        # Find matching cuisine restaurants for query embedding
        matching_indices = candidates[:min(50, len(candidates))]
        query_embedding = gnn_embeddings[matching_indices].mean(axis=0, keepdims=True)
        
        # Graph similarity
        graph_similarities = cosine_similarity(query_embedding, gnn_embeddings[candidates]).flatten()
        
        # Popularity scores
        candidate_popularity = popularity_scores[candidates]
        
        # Combined scores (simplified - just graph + popularity)
        scores = 0.6 * graph_similarities + 0.4 * candidate_popularity
        
        # Get top 10
        top_10_indices_in_candidates = np.argsort(scores)[-10:][::-1]
        top_10_indices = candidates[top_10_indices_in_candidates]
    
    latency = (time.time() - start) * 1000  # Convert to ms
    latencies.append(latency)
    
    print(f"Query {i+1} ({query['location']}, budget={query['budget']}): {latency:.2f}ms ({len(candidates)} candidates)")

print("="*70)
print(f"\nCold Start Latency Statistics:")
print(f"  Mean: {np.mean(latencies):.2f}ms")
print(f"  Median: {np.median(latencies):.2f}ms")
print(f"  Min: {np.min(latencies):.2f}ms")
print(f"  Max: {np.max(latencies):.2f}ms")
print(f"  95th percentile: {np.percentile(latencies, 95):.2f}ms")

# Warm cache test
print("\n" + "="*70)
print("Warm Cache Test (20 repeated queries):")
print("="*70)

warm_latencies = []
test_query = {'location': 'Koramangala 5th Block', 'budget': 1000}

for i in range(20):
    start = time.time()
    
    location_match = df['location'] == test_query['location']
    budget = test_query['budget']
    price_match = (df['price_numeric'] >= budget * 0.7) & (df['price_numeric'] <= budget * 1.3)
    mask = location_match & price_match
    candidates = np.where(mask)[0]
    
    if len(candidates) > 0:
        matching_indices = candidates[:min(50, len(candidates))]
        query_embedding = gnn_embeddings[matching_indices].mean(axis=0, keepdims=True)
        graph_similarities = cosine_similarity(query_embedding, gnn_embeddings[candidates]).flatten()
        candidate_popularity = popularity_scores[candidates]
        scores = 0.6 * graph_similarities + 0.4 * candidate_popularity
        top_10_indices_in_candidates = np.argsort(scores)[-10:][::-1]
    
    latency = (time.time() - start) * 1000
    warm_latencies.append(latency)

print(f"\nWarm Cache Latency Statistics:")
print(f"  Mean: {np.mean(warm_latencies):.2f}ms")
print(f"  Median: {np.median(warm_latencies):.2f}ms")
print(f"  Min: {np.min(warm_latencies):.2f}ms")
print(f"  Max: {np.max(warm_latencies):.2f}ms")

print("\n" + "="*70)
print("BENCHMARK COMPLETE")
print("="*70)
print(f"\nSummary:")
print(f"  Dataset: {len(df):,} restaurants")
print(f"  Embedding dim: {gnn_embeddings.shape[1]}")
print(f"  Average query time: {np.mean(warm_latencies):.2f}ms")
print(f"  Throughput: ~{1000/np.mean(warm_latencies):.0f} queries/second")
