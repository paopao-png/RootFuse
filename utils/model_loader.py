import os

from transformers import AutoModel, AutoTokenizer


SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODEBERT_REMOTE_NAME = "microsoft/codebert-base"
CODEBERT_LOCAL_DIR = os.path.join(SCRIPT_DIR, "codebert-base")
CODEBERT_CACHE_DIR = os.path.join(SCRIPT_DIR, ".hf_cache")
CODEBERT_REQUIRED_FILES = ("config.json", "vocab.json", "merges.txt")

BERT_REMOTE_NAME = "bert-base-cased"
BERT_LOCAL_DIR = os.path.join(SCRIPT_DIR, "bert-base-cased")
BERT_CACHE_DIR = os.path.join(SCRIPT_DIR, ".hf_cache")
BERT_REQUIRED_FILES = ("config.json", "vocab.txt")

CODET5P_REMOTE_NAME = "Salesforce/codet5p-110m-embedding"
CODET5P_LOCAL_DIR = os.path.join(SCRIPT_DIR, "codet5p-110m-embedding")
CODET5P_CACHE_DIR = os.path.join(SCRIPT_DIR, ".hf_cache")


def ensure_codebert_local():
    has_config = all(os.path.exists(os.path.join(CODEBERT_LOCAL_DIR, name)) for name in CODEBERT_REQUIRED_FILES)
    has_weights = any(
        os.path.exists(os.path.join(CODEBERT_LOCAL_DIR, name))
        for name in ("model.safetensors", "pytorch_model.bin")
    )
    if has_config and has_weights:
        return CODEBERT_LOCAL_DIR

    os.makedirs(CODEBERT_LOCAL_DIR, exist_ok=True)
    os.makedirs(CODEBERT_CACHE_DIR, exist_ok=True)
    print(f"[Model] Downloading {CODEBERT_REMOTE_NAME} to {CODEBERT_LOCAL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(
        CODEBERT_REMOTE_NAME,
        cache_dir=CODEBERT_CACHE_DIR,
        proxies={},
    )
    model = AutoModel.from_pretrained(
        CODEBERT_REMOTE_NAME,
        cache_dir=CODEBERT_CACHE_DIR,
        proxies={},
    )
    tokenizer.save_pretrained(CODEBERT_LOCAL_DIR)
    model.save_pretrained(CODEBERT_LOCAL_DIR)
    return CODEBERT_LOCAL_DIR


def load_codebert(device=None):
    local_dir = ensure_codebert_local()
    tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    model = AutoModel.from_pretrained(local_dir, local_files_only=True)
    if device is not None:
        model = model.to(device)
    model.eval()
    return tokenizer, model


def ensure_bert_base_cased_local():
    has_config = all(os.path.exists(os.path.join(BERT_LOCAL_DIR, name)) for name in BERT_REQUIRED_FILES)
    has_weights = _has_transformer_weights(BERT_LOCAL_DIR)
    if has_config and has_weights:
        return BERT_LOCAL_DIR

    os.makedirs(BERT_LOCAL_DIR, exist_ok=True)
    os.makedirs(BERT_CACHE_DIR, exist_ok=True)
    print(f"[Model] Downloading {BERT_REMOTE_NAME} to {BERT_LOCAL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(
        BERT_REMOTE_NAME,
        cache_dir=BERT_CACHE_DIR,
        proxies={},
    )
    model = AutoModel.from_pretrained(
        BERT_REMOTE_NAME,
        cache_dir=BERT_CACHE_DIR,
        proxies={},
    )
    tokenizer.save_pretrained(BERT_LOCAL_DIR)
    model.save_pretrained(BERT_LOCAL_DIR)
    return BERT_LOCAL_DIR


def load_bert_base_cased(device=None):
    local_dir = ensure_bert_base_cased_local()
    tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    model = AutoModel.from_pretrained(local_dir, local_files_only=True)
    if device is not None:
        model = model.to(device)
    model.eval()
    return tokenizer, model


def _has_transformer_weights(model_dir):
    return any(
        os.path.exists(os.path.join(model_dir, name))
        for name in ("model.safetensors", "pytorch_model.bin", "tf_model.h5")
    )


def ensure_codet5p_embedding_local():
    has_config = os.path.exists(os.path.join(CODET5P_LOCAL_DIR, "config.json"))
    if has_config and _has_transformer_weights(CODET5P_LOCAL_DIR):
        return CODET5P_LOCAL_DIR

    os.makedirs(CODET5P_LOCAL_DIR, exist_ok=True)
    os.makedirs(CODET5P_CACHE_DIR, exist_ok=True)
    print(f"[Model] Downloading {CODET5P_REMOTE_NAME} to {CODET5P_LOCAL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(
        CODET5P_REMOTE_NAME,
        cache_dir=CODET5P_CACHE_DIR,
        proxies={},
        trust_remote_code=True,
    )
    model = AutoModel.from_pretrained(
        CODET5P_REMOTE_NAME,
        cache_dir=CODET5P_CACHE_DIR,
        proxies={},
        trust_remote_code=True,
    )
    tokenizer.save_pretrained(CODET5P_LOCAL_DIR)
    model.save_pretrained(CODET5P_LOCAL_DIR)
    return CODET5P_LOCAL_DIR


def load_codet5p_embedding(device=None):
    local_dir = ensure_codet5p_embedding_local()
    tokenizer = AutoTokenizer.from_pretrained(
        local_dir,
        local_files_only=True,
        trust_remote_code=True,
    )
    has_local_remote_code = os.path.exists(
        os.path.join(local_dir, "configuration_codet5p_embedding.py")
    )
    if has_local_remote_code:
        model = AutoModel.from_pretrained(
            local_dir,
            local_files_only=True,
            trust_remote_code=True,
        )
    else:
        try:
            model = AutoModel.from_pretrained(
                CODET5P_REMOTE_NAME,
                cache_dir=CODET5P_CACHE_DIR,
                local_files_only=True,
                trust_remote_code=True,
            )
        except OSError:
            model = AutoModel.from_pretrained(
                CODET5P_REMOTE_NAME,
                cache_dir=CODET5P_CACHE_DIR,
                proxies={},
                trust_remote_code=True,
            )
    if device is not None:
        model = model.to(device)
    model.eval()
    return tokenizer, model
