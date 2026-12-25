import argparse
import csv
import json
import os
import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from rag_search import RAGSearchIO, normalize_patterns

DEFAULT_ALPHA = 0.8
DEFAULT_CANDIDATE_K = 20
DEFAULT_RAG_TOP_K = 3


def load_json_item(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data[0] if data else {}
    return data if isinstance(data, dict) else {}


def iter_target_files(vul_type, labels, limit):
    for label in labels:
        src_dir = os.path.join(SCRIPT_DIR, "data", vul_type, f"sourcecode_functions_{label}")
        if not os.path.isdir(src_dir):
            new_src_dir = os.path.join(SCRIPT_DIR, "data", vul_type, f"sourcecode_functions_{label}_new")
            if os.path.isdir(new_src_dir):
                src_dir = new_src_dir
        if not os.path.isdir(src_dir):
            print(f"Source dir not found: {src_dir}", flush=True)
            continue
        files = sorted(fname for fname in os.listdir(src_dir) if fname.endswith(".json"))
        if limit:
            files = files[:limit]
        for fname in files:
            yield label, os.path.join(src_dir, fname), fname


def iter_explicit_file(file_path):
    path = file_path
    if not os.path.isabs(path):
        path = os.path.join(SCRIPT_DIR, file_path)
    path = os.path.abspath(path)
    fname = os.path.basename(path)
    parent = os.path.basename(os.path.dirname(path))
    if parent.endswith("_0") or parent.endswith("_0_new"):
        label = 0
    elif parent.endswith("_1") or parent.endswith("_1_new"):
        label = 1
    else:
        label = ""
    yield label, path, fname


def get_query_patterns(item):
    return normalize_patterns(item.get("patterns", []))


def export_topk(args):
    if args.file:
        targets = list(iter_explicit_file(args.file))
    else:
        labels = [args.label] if args.label is not None else [0, 1]
        targets = list(iter_target_files(args.type, labels, args.limit))
    if not targets:
        print("No target JSON files found.")
        return

    out_dir = os.path.join(SCRIPT_DIR, "data", args.type)
    os.makedirs(out_dir, exist_ok=True)
    top20_path = os.path.join(out_dir, "rag_records_codet5p_IO_top20.csv")
    top3_path = os.path.join(out_dir, f"rag_records_codet5p_IO_top{args.rag_top_k}.csv")

    searcher = RAGSearchIO()
    retrieval_vul_type = None
    if args.filter_vul_type == "__DATA_TYPE__":
        retrieval_vul_type = args.type
    elif args.filter_vul_type:
        retrieval_vul_type = args.filter_vul_type
    print(f"RAG vul_type filter: {retrieval_vul_type or 'None'}", flush=True)

    with open(top20_path, "w", encoding="utf-8-sig", newline="") as top20_file, open(
        top3_path, "w", encoding="utf-8-sig", newline=""
    ) as top3_file:
        top20_writer = csv.writer(top20_file)
        top3_writer = csv.writer(top3_file)

        top20_writer.writerow([
            "function_file",
            "true_label",
            "rank",
            "report_name",
            "code_similarity",
            "query_patterns",
            "rag_patterns",
            "pattern_jaccard",
            "pattern_overlap",
            "rag_label",
            "rag_vul_type",
            "rag_function",
        ])
        top3_writer.writerow([
            "function_file",
            "true_label",
            "rank",
            "report_name",
            "final_score",
            "code_similarity",
            "pattern_jaccard",
            "pattern_overlap",
            "alpha",
            "query_patterns",
            "rag_patterns",
            "rag_label",
            "rag_vul_type",
            "rag_function",
        ])

        for index, (label, path, fname) in enumerate(targets, 1):
            item = load_json_item(path)
            source_code = item.get("source_code", "")
            if not isinstance(source_code, str) or not source_code.strip():
                print(f"[{index}/{len(targets)}] skip empty source_code: {fname}", flush=True)
                continue

            query_patterns = get_query_patterns(item)
            top20_results = searcher.search(
                source_code,
                top_k=args.candidate_k,
                query_patterns=query_patterns,
                vul_type=retrieval_vul_type,
                alpha=1.0,
                candidate_k=args.candidate_k,
            )
            top3_results = searcher.search(
                source_code,
                top_k=args.rag_top_k,
                query_patterns=query_patterns,
                vul_type=retrieval_vul_type,
                alpha=args.alpha,
                candidate_k=args.candidate_k,
            )

            query_pattern_values = ";".join(query_patterns)
            for rank, result in enumerate(top20_results, 1):
                top20_writer.writerow([
                    fname,
                    label,
                    rank,
                    result.get("source", ""),
                    "{:.6f}".format(result.get("code_score", 0.0)),
                    query_pattern_values,
                    ";".join(result.get("rag_patterns", [])),
                    "{:.6f}".format(result.get("pattern_jaccard", 0.0)),
                    result.get("pattern_overlap", 0),
                    result.get("label", ""),
                    result.get("vul_type", ""),
                    result.get("function_name", ""),
                ])

            for rank, result in enumerate(top3_results, 1):
                top3_writer.writerow([
                    fname,
                    label,
                    rank,
                    result.get("source", ""),
                    "{:.6f}".format(result.get("score", 0.0)),
                    "{:.6f}".format(result.get("code_score", 0.0)),
                    "{:.6f}".format(result.get("pattern_jaccard", 0.0)),
                    result.get("pattern_overlap", 0),
                    args.alpha,
                    query_pattern_values,
                    ";".join(result.get("rag_patterns", [])),
                    result.get("label", ""),
                    result.get("vul_type", ""),
                    result.get("function_name", ""),
                ])

            print(f"[{index}/{len(targets)}] exported: {fname}", flush=True)

    print(f"Top20 CSV saved: {top20_path}", flush=True)
    print(f"Top{args.rag_top_k} CSV saved: {top3_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", default="Reentrancy")
    parser.add_argument("--label", type=int, choices=[0, 1])
    parser.add_argument("--file", help="Optional explicit target JSON file path.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--rag-top-k", type=int, default=DEFAULT_RAG_TOP_K)
    parser.add_argument(
        "--filter-vul-type",
        nargs="?",
        const="__DATA_TYPE__",
        default=None,
        help=(
            "Filter RAG candidates by metadata vul_type. "
            "Use without a value to filter by --type, or pass a value such as Reentrancy."
        ),
    )
    args = parser.parse_args()
    export_topk(args)


if __name__ == "__main__":
    main()
