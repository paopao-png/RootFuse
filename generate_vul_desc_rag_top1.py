import argparse
import csv
import json
import os
import sys
import time
from collections import OrderedDict, defaultdict

from openai import AuthenticationError, OpenAI, PermissionDeniedError
from tqdm import tqdm

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
API_KEY = ""
MODEL = "gpt-5.2"
TOP3_CSV_NAME = "rag_records_codet5p_IO_top3.csv"
RAG_METADATA_PATH = os.path.join(SCRIPT_DIR, "rag_index_IO", "metadata.json")
PROGRESS_BAR_FORMAT = (
    "{desc} |{bar:34}| {n_fmt}/{total_fmt} "
    "({percentage:5.1f}%) elapsed={elapsed} eta={remaining} rate={rate_fmt}"
)


PROMPT_TEMPLATE = """You are a smart contract security expert. Generate an evidence-based English description of the TARGET SAMPLE.

Use the RETRIEVED EXAMPLES to learn the root-cause-oriented analysis approach: how code behavior, sensitive operations, state and asset dependencies, execution conditions, operation ordering, and protection mechanisms are connected to possible consequences. The examples are provided only as references and do not imply that the target has the same behavior or security issue.

Analyze the TARGET SAMPLE and its context independently. Produce one coherent description that explains what the function does and captures the security-relevant causal relationships supported by the target code. Relevant information may include critical state or assets, sensitive operations, data and control dependencies, execution conditions, state changes, operation ordering, protection mechanisms, and their possible effects. Include only information relevant to the target rather than mechanically covering every aspect or following the structure of the examples.

This is a code-description generation task. Do not output a dataset label, binary prediction, risk level, vulnerability classification, or remediation advice.

Return only valid JSON with exactly one key:

{{"source_desc": "A concise, coherent, evidence-based English description."}}

RETRIEVED EXAMPLES:

{retrieved_examples}

TARGET SAMPLE:

{target_sample}
"""


def load_json_item(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data[0] if data else {}
    return data if isinstance(data, dict) else {}


def load_rag_metadata(path=RAG_METADATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return {
        item.get("source", ""): item
        for item in metadata
        if isinstance(item, dict) and item.get("source")
    }


def remove_label_fields(item):
    return {
        key: value
        for key, value in item.items()
        if key not in {"vul_type", "label"}
    }


def make_retrieved_example(item):
    example = dict(item)
    example.setdefault("solc_version", "")
    return example


def make_target_sample(item):
    target_sample = remove_label_fields(item)
    target_sample.setdefault("solc_version", "")
    return target_sample


def ask_openai(client, retrieved_example, target_sample):
    prompt = PROMPT_TEMPLATE.format(
        retrieved_examples=json.dumps(retrieved_example, ensure_ascii=False, indent=2),
        target_sample=json.dumps(target_sample, ensure_ascii=False, indent=2),
    )
    time.sleep(0.3)
    response = client.responses.create(
        model=MODEL,
        input=prompt,
        temperature=0.1,
        store=False,
        text={"format": {"type": "json_object"}},
    )
    if response.status != "completed" or not response.output_text:
        return None
    data = json.loads(response.output_text)
    if not isinstance(data, dict) or set(data) != {"source_desc"}:
        return None
    desc = data["source_desc"]
    return desc.strip() if isinstance(desc, str) else None


def parse_label(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def resolve_source_dir(vul_type, label):
    source_dir = os.path.join(SCRIPT_DIR, "data", vul_type, f"sourcecode_functions_{label}")
    if os.path.isdir(source_dir):
        return source_dir

    new_source_dir = os.path.join(SCRIPT_DIR, "data", vul_type, f"sourcecode_functions_{label}_new")
    if os.path.isdir(new_source_dir):
        return new_source_dir

    return source_dir


def load_top3_groups(vul_type, selected_label=None, limit=None):
    top3_path = os.path.join(SCRIPT_DIR, "data", vul_type, TOP3_CSV_NAME)
    if not os.path.exists(top3_path):
        raise FileNotFoundError(
            f"Top3 CSV not found: {top3_path}. Run export_rag_topk.py first."
        )

    groups = OrderedDict()
    per_label_counts = defaultdict(int)
    with open(top3_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            label = parse_label(row.get("true_label", ""))
            if selected_label is not None and label != selected_label:
                continue

            function_file = row.get("function_file", "")
            if not function_file:
                continue

            key = (label, function_file)
            if key not in groups:
                if limit and per_label_counts[label] >= limit:
                    continue
                groups[key] = []
                per_label_counts[label] += 1
            groups[key].append(row)

    for rows in groups.values():
        rows.sort(key=lambda row: int(row.get("rank") or 0))
        del rows[1:]
    return groups


def load_retrieved_top1_example(top1_rows, rag_metadata):
    missing = []
    if not top1_rows:
        return None, missing

    row = top1_rows[0]
    report_name = row.get("report_name", "")
    item = rag_metadata.get(report_name)
    if item is None:
        missing.append(report_name)
        return None, missing
    return make_retrieved_example(item), missing


def generate_descriptions(vul_type, label=None, limit=None, overwrite=False):
    if not API_KEY.strip():
        print("Set API_KEY before generating descriptions.")
        return

    client = OpenAI(api_key=API_KEY.strip(), base_url="https://api.openai.com/v1", timeout=120)
    rag_metadata = load_rag_metadata()
    groups = load_top3_groups(vul_type, selected_label=label, limit=limit)
    if not groups:
        print("No Top1 rows found for the selected label/limit.")
        return

    print(f"Loaded RAG metadata: {len(rag_metadata)} entries", flush=True)
    print(f"Loaded target groups from Top3 CSV, using rank-1 only: {len(groups)}", flush=True)

    written = skipped = invalid = failed = 0
    pbar = tqdm(
        list(groups.items()),
        desc=f"DESC {vul_type}",
        unit="file",
        ncols=140,
        bar_format=PROGRESS_BAR_FORMAT,
        dynamic_ncols=False,
        leave=True,
    )

    for (true_label, function_file), top1_rows in pbar:
        source_dir = resolve_source_dir(vul_type, true_label)
        input_path = os.path.join(source_dir, function_file)
        output_dir = os.path.join(SCRIPT_DIR, "data", vul_type, f"functions_desc_{true_label}_RAG")
        output_path = os.path.join(output_dir, function_file.replace(".json", ".txt"))

        try:
            if not os.path.exists(input_path):
                failed += 1
                tqdm.write(f"Target JSON not found: {input_path}")
                continue

            os.makedirs(output_dir, exist_ok=True)
            if not overwrite and os.path.exists(output_path) and os.path.getsize(output_path) > 10:
                skipped += 1
                tqdm.write(f"Existing desc: {output_path}")
                continue

            target_item = load_json_item(input_path)
            source_code = target_item.get("source_code", "")
            if not isinstance(source_code, str) or not source_code.strip():
                failed += 1
                tqdm.write(f"[SKIP] Empty source_code: {input_path}")
                continue

            retrieved_example, missing = load_retrieved_top1_example(top1_rows, rag_metadata)
            if missing:
                tqdm.write(f"Missing RAG metadata for {function_file}: {missing}")
            if not retrieved_example:
                invalid += 1
                tqdm.write(f"No retrieved Top1 example found: {function_file}")
                continue

            target_sample = make_target_sample(target_item)
            source_desc = ask_openai(client, retrieved_example, target_sample)
            if not source_desc:
                invalid += 1
                tqdm.write(f"Invalid source_desc JSON: {input_path}")
                continue

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(source_desc)
                f.flush()
                os.fsync(f.fileno())

            written += 1
            tqdm.write(f"Desc saved: {output_path}")
        except (AuthenticationError, PermissionDeniedError):
            pbar.close()
            raise SystemExit("Check your OpenAI API key and model access.") from None
        except Exception as exc:
            failed += 1
            tqdm.write(f"{function_file}: {exc}")

    pbar.close()
    print(
        f"DESC {vul_type}: written={written}, skipped={skipped}, "
        f"invalid={invalid}, failed={failed}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", default="Integer Overflow", help="Dataset directory name under data/.")
    parser.add_argument("--label", type=int, choices=[0, 1], help="0 or 1. If omitted, both are processed.")
    parser.add_argument("--limit", type=int, help="Maximum number of target functions per label.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing .txt descriptions.")
    args = parser.parse_args()

    generate_descriptions(
        args.type,
        label=args.label,
        limit=args.limit,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
