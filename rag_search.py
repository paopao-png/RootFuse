import argparse
import json
import os
import re
import sys
import warnings

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
warnings.filterwarnings("ignore")

import faiss
import numpy as np
import torch

from utils.model_loader import load_codet5p_embedding

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_DIR = os.path.join(SCRIPT_DIR, "rag_index_IO")
DEFAULT_ALPHA = 0.8
DEFAULT_ALPHA_GRID = [0.8, 0.7, 0.6]
DEFAULT_CANDIDATE_K = 20
DEFAULT_TOP_K = 3
DEFAULT_MAX_LENGTH = 512


def preprocess_code(code):
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"(?<!:)//[^\n]*", "", code)
    return "\n".join(line for line in code.split("\n") if line.strip())


def normalize_patterns(patterns):
    if isinstance(patterns, dict):
        patterns = [key for key, enabled in patterns.items() if enabled]
    elif isinstance(patterns, str):
        patterns = [patterns]
    elif not isinstance(patterns, (list, tuple)):
        return []

    labels = (str(item).strip() for item in patterns if item is not None)
    return list(dict.fromkeys(label for label in labels if label))


def jaccard_score(left, right):
    left_set = set(normalize_patterns(left))
    right_set = set(normalize_patterns(right))
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


class RAGSearchIO:

    def __init__(self, index_dir=INDEX_DIR, max_length=DEFAULT_MAX_LENGTH):
        self.index_dir = index_dir
        self.max_length = max_length
        self.index = faiss.read_index(os.path.join(index_dir, "faiss_index.bin"))
        with open(os.path.join(index_dir, "metadata.json"), "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.index_config = {}
        config_path = os.path.join(index_dir, "index_config.json")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                self.index_config = json.load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer, self.model = load_codet5p_embedding(self.device)
        self.model.eval()

    def embed(self, text):
        input_ids = self.tokenizer.encode(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids)

        if isinstance(outputs, (tuple, list)):
            embedding = outputs[0]
        elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            embedding = outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state"):
            embedding = outputs.last_hidden_state.mean(dim=1)
        else:
            embedding = outputs

        if embedding.dim() == 2 and embedding.size(0) == 1:
            embedding = embedding[0]

        vector = embedding.detach().float().cpu().numpy().reshape(1, -1).astype("float32")
        faiss.normalize_L2(vector)
        return vector

    def _candidate_indices(self, vector, candidate_k, vul_type):
        if vul_type:
            search_k = len(self.metadata)
        else:
            search_k = min(candidate_k, len(self.metadata))
        distances, indices = self.index.search(vector, search_k)
        return distances[0], indices[0]

    def search(
        self,
        query_code,
        top_k=DEFAULT_TOP_K,
        query_patterns=None,
        vul_type=None,
        alpha=DEFAULT_ALPHA,
        candidate_k=DEFAULT_CANDIDATE_K,
        pattern_allowlist=None,
    ):
        query_code = preprocess_code(query_code)
        vector = self.embed(query_code)
        distances, indices = self._candidate_indices(vector, candidate_k, vul_type)

        query_patterns = normalize_patterns(query_patterns or [])
        if pattern_allowlist is not None:
            query_patterns = [p for p in query_patterns if p in set(pattern_allowlist)]
        query_pattern_set = set(query_patterns)

        results = []
        for dist, idx in zip(distances, indices):
            if idx < 0 or idx >= len(self.metadata):
                continue

            meta = self.metadata[idx]
            if vul_type and meta.get("vul_type") != vul_type:
                continue

            rag_patterns = normalize_patterns(meta.get("patterns", []))
            if pattern_allowlist is not None:
                allowlist = set(pattern_allowlist)
                rag_patterns = [p for p in rag_patterns if p in allowlist]

            rag_pattern_set = set(rag_patterns)
            intersection = query_pattern_set & rag_pattern_set
            union = query_pattern_set | rag_pattern_set
            pattern_score = len(intersection) / len(union) if union else 0.0
            code_score = float(dist)
            score = float(alpha * code_score + (1.0 - alpha) * pattern_score)
            results.append({
                "score": score,
                "code_score": code_score,
                "cosine_score": code_score,
                "pattern_score": pattern_score,
                "pattern_jaccard": pattern_score,
                "pattern_overlap": len(intersection),
                "pattern_union": len(union),
                "query_patterns": query_patterns,
                "source_desc": meta.get("source_desc", ""),
                "vul_type": meta.get("vul_type", ""),
                "label": meta.get("label", ""),
                "function_name": meta.get("function_name", ""),
                "source_code": meta.get("source_code", ""),
                "min_context": meta.get("min_context", {}),
                "patterns": rag_patterns,
                "pattern_evidence": meta.get("pattern_evidence", []),
                "rag_patterns": rag_patterns,
                "source": meta.get("source", ""),
            })

            if vul_type and len(results) >= candidate_k:
                break

        results.sort(key=lambda row: row["score"], reverse=True)
        return results[:top_k]

    def search_alpha_grid(
        self,
        query_code,
        alphas=None,
        top_k=DEFAULT_TOP_K,
        query_patterns=None,
        vul_type=None,
        candidate_k=DEFAULT_CANDIDATE_K,
    ):
        alphas = alphas or DEFAULT_ALPHA_GRID
        return {
            str(alpha): self.search(
                query_code,
                top_k=top_k,
                query_patterns=query_patterns,
                vul_type=vul_type,
                alpha=alpha,
                candidate_k=candidate_k,
            )
            for alpha in alphas
        }


RAGSearch = RAGSearchIO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_file", help="Path to .sol query file")
    parser.add_argument("--index-dir", default=INDEX_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--alpha-grid", type=float, nargs="*", default=None)
    parser.add_argument("--vul-type", default=None)
    parser.add_argument("--patterns", nargs="*", default=None)
    args = parser.parse_args()

    with open(args.query_file, "r", encoding="utf-8") as f:
        query_code = f.read()

    searcher = RAGSearchIO(index_dir=args.index_dir)
    query_patterns = normalize_patterns(args.patterns or [])

    if args.alpha_grid:
        grouped = searcher.search_alpha_grid(
            query_code,
            alphas=args.alpha_grid,
            top_k=args.top_k,
            query_patterns=query_patterns,
            vul_type=args.vul_type,
            candidate_k=args.candidate_k,
        )
        for alpha, results in grouped.items():
            print(f"\nalpha={alpha}")
            for i, result in enumerate(results):
                print(
                    f"[{i + 1}] score={result['score']:.4f} "
                    f"code={result['code_score']:.4f} "
                    f"jaccard={result['pattern_jaccard']:.4f}"
                )
                print(f"    vul_type: {result['vul_type']} label: {result['label']}")
                print(f"    patterns: {result['rag_patterns']}")
                print(f"    source: {result['source']}")
        return

    results = searcher.search(
        query_code,
        top_k=args.top_k,
        query_patterns=query_patterns,
        vul_type=args.vul_type,
        alpha=args.alpha,
        candidate_k=args.candidate_k,
    )
    for i, result in enumerate(results):
        print(
            f"[{i + 1}] score={result['score']:.4f} "
            f"code={result['code_score']:.4f} "
            f"jaccard={result['pattern_jaccard']:.4f}"
        )
        print(f"    vul_type: {result['vul_type']} label: {result['label']}")
        print(f"    patterns: {result['rag_patterns']}")
        print(f"    desc: {result['source_desc'][:200]}...")
        print(f"    source: {result['source']}\n")


if __name__ == "__main__":
    main()
