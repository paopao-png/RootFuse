import argparse
import csv
import json
import os
import sys
import warnings

import torch
from tqdm import tqdm

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

sys.path.insert(0, SCRIPT_DIR)
from rag_search import preprocess_code
from utils.model_loader import CODEBERT_REMOTE_NAME, load_codebert


def get_model():
    return load_codebert(DEVICE)


def load_json_item(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data[0] if data else {}
    return data if isinstance(data, dict) else {}


def clean_description(text):
    return text.replace("*", "").replace("`", "").strip()


def resolve_source_dir(data_dir, label):
    source_dir = os.path.join(data_dir, f"sourcecode_functions_{label}")
    if os.path.isdir(source_dir):
        return source_dir

    new_source_dir = os.path.join(data_dir, f"sourcecode_functions_{label}_new")
    if os.path.isdir(new_source_dir):
        return new_source_dir

    return source_dir


def embed_text(text, tokenizer, model):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512,
    ).to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)

    token_embeddings = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * attention_mask, dim=1)
    counts = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
    return (summed / counts).cpu().numpy()[0].tolist()


def write_embeddings(rows, output_csv):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["contract_name", "embeddings", "label"])
        writer.writerows(rows)
    print(f"  -> {output_csv} ({len(rows)} entries)")


def process_source_json_dir(input_dir, output_csv, label, tokenizer, model):
    rows = []
    if not os.path.isdir(input_dir):
        print(f"  SKIP missing source dir: {input_dir}")
        write_embeddings(rows, output_csv)
        return

    files = sorted(f for f in os.listdir(input_dir) if f.endswith(".json"))
    for fname in tqdm(files, desc=f"  {os.path.basename(input_dir)}"):
        fpath = os.path.join(input_dir, fname)
        item = load_json_item(fpath)
        source_code = item.get("source_code", "")
        if not isinstance(source_code, str) or not source_code.strip():
            continue

        text = preprocess_code(source_code)
        emb = embed_text(text, tokenizer, model)
        rows.append([fname, json.dumps(emb), label])

    write_embeddings(rows, output_csv)


def process_desc_dir(input_dir, output_csv, label, tokenizer, model):
    rows = []
    if not os.path.isdir(input_dir):
        print(f"  SKIP missing desc dir: {input_dir}")
        write_embeddings(rows, output_csv)
        return

    files = sorted(f for f in os.listdir(input_dir) if f.endswith(".txt"))
    for fname in tqdm(files, desc=f"  {os.path.basename(input_dir)}"):
        fpath = os.path.join(input_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            text = clean_description(f.read())
        if not text:
            continue

        emb = embed_text(text, tokenizer, model)
        rows.append([fname, json.dumps(emb), label])

    write_embeddings(rows, output_csv)


def run_embedding(vul_type):
    data_dir = os.path.join(SCRIPT_DIR, "data", vul_type)
    out_dir = os.path.join(data_dir, "embeddings")

    tokenizer, model = get_model()
    print(f"Device: {DEVICE}")
    print(f"Embedding model: {CODEBERT_REMOTE_NAME}")

    for label in [0, 1]:
        label_str = str(label)
        src_dir = resolve_source_dir(data_dir, label_str)
        desc_dir = os.path.join(data_dir, f"functions_desc_{label_str}_RAG")

        process_source_json_dir(
            src_dir,
            os.path.join(out_dir, f"embeddings_code_{label}.csv"),
            label,
            tokenizer,
            model,
        )
        process_desc_dir(
            desc_dir,
            os.path.join(out_dir, f"embeddings_desc_{label}_RAG.csv"),
            label,
            tokenizer,
            model,
        )

    print("Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", default="Reentrancy_new")
    args = parser.parse_args()
    run_embedding(args.type)


if __name__ == "__main__":
    main()
