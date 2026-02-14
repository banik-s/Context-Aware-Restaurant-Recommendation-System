# Performance Benchmarks - Hybrid Recommendation System

## System Specifications
- **Dataset Size:** 51,717 restaurants
- **Embedding Dimension:** 128
- **Graph Architecture:** 6 edge types, 5.3M edges

## Query Latency Results

### Cold Start (First 5 queries)
- **Mean:** 1.36ms
- **Median:** 1.26ms
- **Min:** 1.17ms
- **Max:** 1.65ms
- **95th percentile:** 1.62ms

### Warm Cache (20 repeated queries)
- **Mean:** 1.20ms
- **Median:** 1.19ms
- **Min:** 1.14ms
- **Max:** 1.29ms

## Throughput
- **~833 queries/second**

## Model Performance
- **GNN MAE:** 0.24 stars
- **Hybrid Scoring:** 40% Content + 40% GNN + 20% Popularity

## Benchmark Details

### Test Queries
1. Koramangala 5th Block, budget=1000 (764 candidates) - 1.51ms
2. BTM, budget=400 (2,845 candidates) - 1.65ms
3. Indiranagar, budget=600 (628 candidates) - 1.23ms
4. Whitefield, budget=800 (484 candidates) - 1.17ms
5. Jayanagar, budget=500 (769 candidates) - 1.26ms

### Operations Measured
- Location filtering
- Budget-based price matching
- GNN embedding similarity computation
- Popularity scoring
- Top-K selection (K=10)

---
**Date:** 2026-02-14
**Environment:** macOS, Python 3.13
**Hardware:** MacBook Pro (Apple Silicon)
