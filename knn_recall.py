#!/usr/bin/env python3

import os
import json
import argparse
from dotenv import load_dotenv
from elasticsearch import Elasticsearch

# =========================
# Defaults
# =========================

load_dotenv()

ES_HOST = os.getenv("ES_HOST")
ES_USERNAME = os.getenv("ES_USERNAME")
ES_PASSWORD = os.getenv("ES_PASSWORD")
INDEX_NAME = os.getenv("INDEX_NAME")
VECTOR_FIELD = os.getenv("VECTOR_FIELD")

QUERY_VECTOR_FILE = "query_vector.json"
GROUND_TRUTH_FILE = "ground_truth_topk.json"


# =========================
# Utility functions
# =========================

def load_query_vector(path):
    with open(path) as f:
        return json.load(f)


def load_ground_truth(path):
    with open(path) as f:
        data = json.load(f)

    # Support both formats:
    # ["doc_id", ...] OR [{"doc_id": "...", "score": ...}]
    if isinstance(data[0], dict):
        return [x["doc_id"] for x in data]

    return data


def recall_at_k(ground_truth_ids, knn_ids, k):
    effective_k = min(k, len(ground_truth_ids))
    gt_topk = ground_truth_ids[:effective_k]
    knn_topk = knn_ids[:effective_k]

    intersection = set(gt_topk) & set(knn_topk)
    return len(intersection) / effective_k


def run_knn_query(es, query_vector, k, num_candidates):
    body = {
        "size": k,
        "_source": False,
        "knn": {
            "field": VECTOR_FIELD,
            "query_vector": query_vector,
            "k": k,
            "num_candidates": num_candidates
        }
    }

    resp = es.search(index=INDEX_NAME, body=body)
    return [hit["_id"] for hit in resp["hits"]["hits"]]


# =========================
# Main
# =========================

def main():
    parser = argparse.ArgumentParser(description="Evaluate kNN recall@K")

    parser.add_argument(
        "--k",
        type=int,
        required=True,
        help="Number of nearest neighbors (k)"
    )

    parser.add_argument(
        "--num-candidates",
        type=int,
        required=True,
        help="Number of HNSW candidates"
    )

    args = parser.parse_args()

    es = Elasticsearch(ES_HOST, basic_auth=(ES_USERNAME, ES_PASSWORD), request_timeout=120)

    query_vector = load_query_vector(QUERY_VECTOR_FILE)
    ground_truth_ids = load_ground_truth(GROUND_TRUTH_FILE)

    knn_ids = run_knn_query(
        es,
        query_vector,
        args.k,
        args.num_candidates
    )

    recall = recall_at_k(ground_truth_ids, knn_ids, args.k)

    print("\nRecall evaluation")
    print("=================")
    print(f"k               : {args.k}")
    print(f"num_candidates  : {args.num_candidates}")
    print(f"effective_k     : {min(args.k, len(ground_truth_ids))}")
    print(f"Recall@{args.k}       : {recall:.4f}")


if __name__ == "__main__":
    main()


