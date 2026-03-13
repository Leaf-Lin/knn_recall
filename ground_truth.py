#!/usr/bin/env python3

import os
import json
import heapq
import numpy as np
from dotenv import load_dotenv
from elasticsearch import Elasticsearch

# =========================
# Configuration
# =========================

load_dotenv()

ES_HOST = os.getenv("ES_HOST")
ES_USERNAME = os.getenv("ES_USERNAME")
ES_PASSWORD = os.getenv("ES_PASSWORD")
INDEX_NAME = os.getenv("INDEX_NAME")
VECTOR_FIELD = os.getenv("VECTOR_FIELD")


QUERY_VECTOR_FILE = "query_vector.json"   # MUST be JSON
TOP_K = 300
SCROLL_SIZE = 2000
SCROLL_TIMEOUT = "5m"

# =========================
# Utility functions
# =========================

def load_query_vector_json(path):
    """
    Load query vector from a JSON file containing a list of floats.
    Example:
    [0.0123, -0.9981, 0.4412, ...]
    """
    with open(path, "r") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Query vector JSON must be a list of floats")

    vec = np.array(data, dtype=np.float32)

    if vec.ndim != 1:
        raise ValueError("Query vector must be 1-dimensional")

    return vec


def normalize_vector(v):
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("Zero-norm vector encountered")
    return v / norm


def normalize_vectors(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero-norm vector encountered in document vectors")
    return vectors / norms


# =========================
# Main logic
# =========================

def main():
    print("Connecting to Elasticsearch...")
    es = Elasticsearch(ES_HOST, basic_auth=(ES_USERNAME, ES_PASSWORD), request_timeout=120)

    print("Loading query vector from JSON...")
    query_vec = load_query_vector_json(QUERY_VECTOR_FILE)
    query_vec = normalize_vector(query_vec)

    print("Query vector dimension:", query_vec.shape[0])
    print("Starting scroll over index:", INDEX_NAME)

    search_body = {
        "size": SCROLL_SIZE,
        "_source": [VECTOR_FIELD],
        "query": {"match_all": {}}
    }

    resp = es.search(
        index=INDEX_NAME,
        body=search_body,
        scroll=SCROLL_TIMEOUT
    )

    scroll_id = resp["_scroll_id"]
    hits = resp["hits"]["hits"]

    # Min-heap to keep top-K (score, doc_id)
    top_k_heap = []

    total_docs = 0
    skipped_docs = 0

    while hits:
        batch_vectors = []
        batch_ids = []

        for hit in hits:
            src = hit.get("_source", {})
            if VECTOR_FIELD not in src:
                skipped_docs += 1
                continue

            batch_vectors.append(src[VECTOR_FIELD])
            batch_ids.append(hit["_id"])

        if batch_vectors:
            batch_vectors = np.array(batch_vectors, dtype=np.float32)
            batch_vectors = normalize_vectors(batch_vectors)

            # Exact cosine similarity = dot product
            scores = batch_vectors @ query_vec

            for score, doc_id in zip(scores, batch_ids):
                if len(top_k_heap) < TOP_K:
                    heapq.heappush(top_k_heap, (float(score), doc_id))
                else:
                    if score > top_k_heap[0][0]:
                        heapq.heapreplace(top_k_heap, (float(score), doc_id))

        total_docs += len(hits)

        if total_docs % 10000 == 0:
            print(f"Processed {total_docs} docs (skipped {skipped_docs})")

        resp = es.scroll(
            scroll_id=scroll_id,
            scroll=SCROLL_TIMEOUT
        )
        scroll_id = resp["_scroll_id"]
        hits = resp["hits"]["hits"]

    es.clear_scroll(scroll_id=scroll_id)

    print(f"\nFinished.")
    print(f"Total documents processed: {total_docs}")
    print(f"Documents skipped (no vector): {skipped_docs}")

    # Sort final Top-K in descending similarity
    top_k_sorted = sorted(top_k_heap, key=lambda x: x[0], reverse=True)

    print("\nTop-K ground truth results:")
    for rank, (score, doc_id) in enumerate(top_k_sorted, start=1):
        print(f"{rank:3d}  score={score:.6f}  doc_id={doc_id}")

    # Write ground truth to file
    output_file = "ground_truth_topk.json"
    with open(output_file, "w") as f:
        json.dump(
            [{"doc_id": doc_id, "score": score} for score, doc_id in top_k_sorted],
            f,
            indent=2
        )

    print(f"\nGround truth written to {output_file}")


if __name__ == "__main__":
    main()
