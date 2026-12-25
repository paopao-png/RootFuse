import argparse
import json
import os
import pickle
import re
import sys
import warnings

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
warnings.filterwarnings("ignore")

import faiss
import numpy as np
import torch
from tqdm import tqdm

from utils.model_loader import CODET5P_REMOTE_NAME, load_codet5p_embedding
from rag_search import normalize_patterns

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(SCRIPT_DIR, "generate_vul_reports", "reports_desc_vuls_IO")
INDEX_DIR = os.path.join(SCRIPT_DIR, "rag_index_IO")
DEFAULT_MAX_LENGTH = 512
DEFAULT_CANDIDATE_K = 20
DEFAULT_FINAL_TOP_K = 3
DEFAULT_ALPHA_GRID = [0.8, 0.7, 0.6]


def preprocess_code(code):
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"(?<!:)//[^\n]*", "", code)
    return "\n".join(line for line in code.split("\n") if line.strip())


class CodeT5pRAGIndexBuilderIO:

    def __init__(
        self,
        reports_dir=REPORTS_DIR,
        index_dir=INDEX_DIR,
        model_name=CODET5P_REMOTE_NAME,
        max_length=DEFAULT_MAX_LENGTH,
    ):
        self.reports_dir = reports_dir
        self.index_dir = index_dir
        self.model_name = model_name
        self.max_length = max_length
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

        vector = embedding.detach().float().cpu().numpy().reshape(-1)
        return vector.astype("float32")

    @staticmethod
    def _first_item(data):
        if isinstance(data, list):
            return data[0] if data else {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _metadata_from_item(fname, item, source_code):
        return {
            "source": fname,
            "vul_type": item.get("vul_type", ""),
            "label": item.get("label", ""),
            "function_name": item.get("function_name", ""),
            "solc_version": item.get("solc_version", ""),
            "source_code": source_code,
            "min_context": item.get("min_context", {}),
            "patterns": normalize_patterns(item.get("patterns", [])),
            "pattern_evidence": item.get("pattern_evidence", []),
            "source_desc": item.get("source_desc", ""),
        }

    def build(self):
        os.makedirs(self.index_dir, exist_ok=True)

        metadata = []
        vectors = []
        skipped = 0
        skipped_files = []
        files = sorted(f for f in os.listdir(self.reports_dir) if f.endswith(".json"))
        print(f"Loading {len(files)} JSON reports from {self.reports_dir}...")
        print(f"Embedding model: {self.model_name}")
        print(f"Device: {self.device}")

        for fname in tqdm(files, desc="Embedding reports", unit="file"):
            fpath = os.path.join(self.reports_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8-sig") as f:
                    data = json.load(f)
            except Exception as exc:
                skipped += 1
                skipped_files.append(
                    {"source": fname, "reason": f"{type(exc).__name__}: {exc}"}
                )
                tqdm.write(f"SKIP invalid JSON: {fname}: {exc}")
                continue

            item = self._first_item(data)
            source_code = item.get("source_code", "")
            if not isinstance(source_code, str) or not source_code.strip():
                skipped += 1
                skipped_files.append({"source": fname, "reason": "empty source_code"})
                continue

            vectors.append(self.embed(preprocess_code(source_code)))
            metadata.append(self._metadata_from_item(fname, item, source_code))

        if not vectors:
            raise RuntimeError(f"No valid source_code entries found in {self.reports_dir}")

        vectors = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(vectors)

        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        faiss.write_index(index, os.path.join(self.index_dir, "faiss_index.bin"))
        with open(os.path.join(self.index_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        with open(os.path.join(self.index_dir, "vectors.pkl"), "wb") as f:
            pickle.dump(vectors, f)
        with open(os.path.join(self.index_dir, "index_config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_name": self.model_name,
                    "embedding_dim": int(dim),
                    "normalization": "L2",
                    "faiss_index": "IndexFlatIP",
                    "candidate_k": DEFAULT_CANDIDATE_K,
                    "final_top_k": DEFAULT_FINAL_TOP_K,
                    "alpha_grid": DEFAULT_ALPHA_GRID,
                    "score_formula": "alpha * code_score + (1 - alpha) * pattern_jaccard",
                    "pattern_score": "Jaccard = |Pq ∩ Pd| / |Pq ∪ Pd|",
                    "max_length": self.max_length,
                    "reports_dir": self.reports_dir,
                    "skipped_files": skipped_files,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        print(f"\nIndex built: {len(metadata)} entries, skipped={skipped}, dim={dim}")
        print(f"Saved to {self.index_dir}")
        return index, metadata


RAGIndexBuilder = CodeT5pRAGIndexBuilderIO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", default=REPORTS_DIR)
    parser.add_argument("--index-dir", default=INDEX_DIR)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    args = parser.parse_args()

    CodeT5pRAGIndexBuilderIO(
        reports_dir=args.reports_dir,
        index_dir=args.index_dir,
        max_length=args.max_length,
    ).build()


if __name__ == "__main__":
    main()
