import argparse
import csv
import json
import os
import random
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


class CombinedEmbeddingDataset:

    def __init__(self, code_file_0, code_file_1, desc_file_0, desc_file_1):
        code_data = self._load_csv(code_file_0) + self._load_csv(code_file_1)
        desc_data = self._load_csv(desc_file_0) + self._load_csv(desc_file_1)
        desc_map = {self._key(name): embedding for name, embedding, _ in desc_data}

        self.code_embeddings = []
        self.desc_embeddings = []
        self.labels = []

        missing_desc = []
        for name, code_embedding, label in code_data:
            key = self._key(name)
            if key in desc_map:
                self.code_embeddings.append(code_embedding)
                self.desc_embeddings.append(desc_map[key])
                self.labels.append(label)
            else:
                missing_desc.append(name)

        print(f"  [Align] code={len(code_data)}, desc={len(desc_data)}, matched={len(self.labels)}")
        if missing_desc:
            print(f"  [Align] missing desc for {len(missing_desc)} code samples")
        if not self.labels:
            raise RuntimeError("No aligned code/description embedding pairs found.")

    @staticmethod
    def _key(name):
        return os.path.splitext(name)[0]

    @staticmethod
    def _load_csv(path):
        if not os.path.exists(path):
            print(f"  [WARN] Missing embedding CSV: {path}")
            return []

        rows = []
        with open(path, "r", encoding="utf-8") as input_file:
            for row in csv.DictReader(input_file):
                rows.append((row["contract_name"], json.loads(row["embeddings"]), int(row["label"])))
        return rows


class CombinedEmbeddingClassifier(nn.Module):

    def __init__(
        self,
        desc_dim=768,
        code_dim=768,
        projection_dim=256,
        hidden_dim=128,
        dropout=0.3,
    ):
        super().__init__()
        self.code_projector = nn.Linear(code_dim, projection_dim)
        self.desc_projector = nn.Linear(desc_dim, projection_dim)
        self.gate = nn.Sequential(
            nn.Linear(projection_dim * 2, projection_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(projection_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, desc_features, code_features):
        code_projected = self.code_projector(code_features)
        desc_projected = self.desc_projector(desc_features)
        gate = self.gate(torch.cat([code_projected, desc_projected], dim=1))
        fused_features = gate * code_projected + (1.0 - gate) * desc_projected
        return self.classifier(fused_features)


def set_random_seed(seed=6742):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True


def augment_minority_class(desc_features, code_features, labels):
    positive_indices = np.where(labels == 1)[0]
    negative_indices = np.where(labels == 0)[0]
    if len(positive_indices) == 0 or len(positive_indices) >= len(negative_indices):
        return desc_features, code_features, labels

    copy_count = len(negative_indices) // len(positive_indices) - 1
    if copy_count <= 0:
        return desc_features, code_features, labels

    augmented_desc = np.concatenate([desc_features] + [desc_features[positive_indices]] * copy_count)
    augmented_code = np.concatenate([code_features] + [code_features[positive_indices]] * copy_count)
    augmented_labels = np.concatenate([labels] + [labels[positive_indices]] * copy_count)
    shuffle_indices = np.random.permutation(len(augmented_labels))
    return augmented_desc[shuffle_indices], augmented_code[shuffle_indices], augmented_labels[shuffle_indices]


def train_model(model, train_loader, args, device):
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for desc_features, code_features, targets in train_loader:
            if desc_features.size(0) == 1:
                continue
            desc_features = desc_features.to(device)
            code_features = code_features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(desc_features, code_features).view(-1)
            loss = criterion(logits, targets.view(-1))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        scheduler.step()
        avg_loss = np.mean(losses) if losses else float("nan")
        print(f"Epoch {epoch + 1}/{args.epochs}, loss={avg_loss:.4f}, lr={scheduler.get_last_lr()[0]:.6f}")

    return model


def train_one_fold(model, train_loader, val_loader, args, device):
    model = train_model(model, train_loader, args, device)
    model.eval()
    true_labels, probabilities = [], []
    with torch.no_grad():
        for desc_features, code_features, targets in val_loader:
            desc_features = desc_features.to(device)
            code_features = code_features.to(device)
            logits = model(desc_features, code_features).view(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
            probabilities.extend(probs)
            true_labels.extend(targets.numpy())

    predictions = (np.array(probabilities) >= args.threshold).astype(int)
    accuracy = accuracy_score(true_labels, predictions)
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        true_labels, predictions, average="binary", zero_division=0
    )
    return f1_score, accuracy, precision, recall, true_labels, predictions


def save_fold_model(args, model, fold, desc_dim, code_dim, train_labels, augmented_labels):
    checkpoint_dir = args.model_dir or os.path.join(
        SCRIPT_DIR, "data", args.type, "checkpoints"
    )
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(
        checkpoint_dir,
        f"codebert_gated_p{args.projection_dim}_h{args.hidden_dim}_fold{fold}.pt",
    )
    model_state_dict = {
        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
    }
    torch.save(
        {
            "format_version": 1,
            "model_state_dict": model_state_dict,
            "model_config": {
                "desc_dim": int(desc_dim),
                "code_dim": int(code_dim),
                "projection_dim": args.projection_dim,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
            },
            "threshold": args.threshold,
            "no_rag": args.no_rag,
            "seed": args.seed,
            "train_dataset": args.type,
            "fold": fold,
            "fold_count": args.folds,
            "original_train_class_counts": {
                "positive": int(np.sum(train_labels == 1)),
                "negative": int(np.sum(train_labels == 0)),
            },
            "oversampled_train_class_counts": {
                "positive": int(np.sum(augmented_labels == 1)),
                "negative": int(np.sum(augmented_labels == 0)),
            },
        },
        checkpoint_path,
    )
    print(f"  [CHECKPOINT] Saved fold {fold} model to: {os.path.abspath(checkpoint_path)}")


def k_fold_cross_validation(code_embeddings, desc_embeddings, labels, args, device):
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_results = []
    all_true_labels, all_predictions = [], []

    for fold, (train_indices, val_indices) in enumerate(splitter.split(code_embeddings, labels), 1):
        desc_train = desc_embeddings[train_indices]
        code_train = code_embeddings[train_indices]
        labels_train = labels[train_indices]
        desc_val = desc_embeddings[val_indices]
        code_val = code_embeddings[val_indices]
        labels_val = labels[val_indices]

        desc_train, code_train, labels_train = augment_minority_class(desc_train, code_train, labels_train)

        train_dataset = TensorDataset(
            torch.tensor(desc_train).float(),
            torch.tensor(code_train).float(),
            torch.tensor(labels_train).float(),
        )
        val_dataset = TensorDataset(
            torch.tensor(desc_val).float(),
            torch.tensor(code_val).float(),
            torch.tensor(labels_val).float(),
        )
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

        model = CombinedEmbeddingClassifier(
            desc_dim=desc_embeddings.shape[1],
            code_dim=code_embeddings.shape[1],
            projection_dim=args.projection_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        )
        f1_score, accuracy, precision, recall, true_labels, predictions = train_one_fold(
            model, train_loader, val_loader, args, device
        )
        if args.save_fold_models:
            save_fold_model(
                args,
                model,
                fold,
                desc_embeddings.shape[1],
                code_embeddings.shape[1],
                labels[train_indices],
                labels_train,
            )

        fold_results.append(
            {
                "fold": fold,
                "f1": f1_score,
                "acc": accuracy,
                "prec": precision,
                "rec": recall,
                "threshold": args.threshold,
            }
        )
        all_true_labels.extend(true_labels)
        all_predictions.extend(predictions)

    return fold_results, all_true_labels, all_predictions


def load_training_data(args):
    embeddings_dir = os.path.join(SCRIPT_DIR, "data", args.type, "embeddings")
    dataset = CombinedEmbeddingDataset(
        os.path.join(embeddings_dir, "embeddings_code_0.csv"),
        os.path.join(embeddings_dir, "embeddings_code_1.csv"),
        os.path.join(embeddings_dir, "embeddings_desc_0_RAG.csv"),
        os.path.join(embeddings_dir, "embeddings_desc_1_RAG.csv"),
    )

    code_embeddings = np.asarray(dataset.code_embeddings, dtype=np.float32)
    desc_embeddings = np.asarray(dataset.desc_embeddings, dtype=np.float32)
    labels = np.asarray(dataset.labels, dtype=np.int64)

    if args.no_rag:
        desc_embeddings = code_embeddings
        print("[ABLATION] Using source_code embeddings as desc embeddings")

    if code_embeddings.shape[1] != desc_embeddings.shape[1]:
        raise ValueError(
            f"Code/desc embedding dimensions must match: "
            f"{code_embeddings.shape[1]} != {desc_embeddings.shape[1]}"
        )

    return dataset, code_embeddings, desc_embeddings, labels


def validate_labels(labels, args):
    positive_count = int(np.sum(labels == 1))
    negative_count = int(np.sum(labels == 0))
    print(
        f"Samples: {len(labels)} total, {positive_count} positive, {negative_count} negative"
    )
    if positive_count == 0 or negative_count == 0:
        raise RuntimeError("Training needs both positive and negative samples.")
    return positive_count, negative_count


def do_train_and_evaluate(args):
    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(
        "Training method: CodeBERT 768 embeddings + gated fusion "
        f"(projection_dim={args.projection_dim}, hidden_dim={args.hidden_dim}, "
        f"dropout={args.dropout:.2f}, threshold={args.threshold:.2f})"
    )

    dataset, code_embeddings, desc_embeddings, labels = load_training_data(args)
    print(f"Embedding dim: {code_embeddings.shape[1]} | ", end="")
    positive_count, negative_count = validate_labels(labels, args)
    if args.folds > min(positive_count, negative_count):
        raise ValueError(f"--folds must be <= min(class counts)={min(positive_count, negative_count)}")

    fold_results, all_true_labels, all_predictions = k_fold_cross_validation(
        code_embeddings, desc_embeddings, labels, args, device
    )

    accuracies = [result["acc"] for result in fold_results]
    precisions = [result["prec"] for result in fold_results]
    recalls = [result["rec"] for result in fold_results]
    f1_scores = [result["f1"] for result in fold_results]
    matrix = confusion_matrix(all_true_labels, all_predictions)

    print(f"\n{'=' * 60}")
    print(f"[{args.type}] {args.folds}-fold results:")
    print(f"  Mean Accuracy : {np.mean(accuracies):.4f} +/- {np.std(accuracies):.4f}")
    print(f"  Mean Precision: {np.mean(precisions):.4f} +/- {np.std(precisions):.4f}")
    print(f"  Mean Recall   : {np.mean(recalls):.4f} +/- {np.std(recalls):.4f}")
    print(f"  Mean F1-score : {np.mean(f1_scores):.4f} +/- {np.std(f1_scores):.4f}")
    print("  Total Confusion Matrix:")
    print(f"  [[{matrix[0][0]:4d} {matrix[0][1]:4d}]")
    print(f"   [{matrix[1][0]:4d} {matrix[1][1]:4d}]]")


def train_and_save_final_model(args):
    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Training one final model on all available samples.")

    _, code_embeddings, desc_embeddings, labels = load_training_data(args)
    print(f"Embedding dim: {code_embeddings.shape[1]} | ", end="")
    positive_count, negative_count = validate_labels(labels, args)
    desc_train, code_train, labels_train = augment_minority_class(
        desc_embeddings, code_embeddings, labels
    )
    print(
        f"After minority oversampling: {len(labels_train)} samples, "
        f"{int(np.sum(labels_train == 1))} positive, {int(np.sum(labels_train == 0))} negative"
    )

    train_dataset = TensorDataset(
        torch.tensor(desc_train).float(),
        torch.tensor(code_train).float(),
        torch.tensor(labels_train).float(),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    model = CombinedEmbeddingClassifier(
        desc_dim=desc_embeddings.shape[1],
        code_dim=code_embeddings.shape[1],
        projection_dim=args.projection_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )
    model = train_model(model, train_loader, args, device)

    checkpoint_path = args.save_model or os.path.join(
        SCRIPT_DIR,
        "data",
        args.type,
        f"codebert_gated_final_p{args.projection_dim}_h{args.hidden_dim}.pt",
    )
    checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_state_dict": model.state_dict(),
            "model_config": {
                "desc_dim": int(desc_embeddings.shape[1]),
                "code_dim": int(code_embeddings.shape[1]),
                "projection_dim": args.projection_dim,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
            },
            "threshold": args.threshold,
            "no_rag": args.no_rag,
            "seed": args.seed,
            "train_dataset": args.type,
            "original_class_counts": {"positive": positive_count, "negative": negative_count},
            "oversampled_class_counts": {
                "positive": int(np.sum(labels_train == 1)),
                "negative": int(np.sum(labels_train == 0)),
            },
        },
        checkpoint_path,
    )
    print(f"\n[CHECKPOINT] Saved final model to: {os.path.abspath(checkpoint_path)}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", default="Reentrancy_new")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--projection-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--no-rag", action="store_true")
    parser.add_argument("--seed", type=int, default=6742)
    parser.add_argument(
        "--save-fold-models",
        action="store_true",
        help="Save one checkpoint after each cross-validation fold finishes training.",
    )
    parser.add_argument(
        "--model-dir",
        help="Directory for --save-fold-models checkpoints. Defaults to the dataset checkpoints directory.",
    )
    parser.add_argument(
        "--train-final",
        action="store_true",
        help="Train one model on all samples and save its checkpoint instead of cross-validating.",
    )
    parser.add_argument(
        "--save-model",
        help="Checkpoint path used with --train-final. Defaults to the dataset directory.",
    )
    args = parser.parse_args()
    if args.train_final:
        train_and_save_final_model(args)
    else:
        do_train_and_evaluate(args)


if __name__ == "__main__":
    main()
