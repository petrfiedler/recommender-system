#!/usr/bin/env python3
import argparse
import datetime
import os
import re
import pickle
from typing import Dict, Set

import torch
import torchmetrics
import numpy as np

import npfl138

npfl138.require_version("2425.4")

parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=2048, type=int, help="Batch size.")
parser.add_argument("--epochs", default=30, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument(
    "--threads", default=0, type=int, help="Maximum number of threads to use."
)
parser.add_argument(
    "--data_file",
    default="data/input/batch_final.npy",
    type=str,
    help="Path to the interaction data matrix.",
)
parser.add_argument(
    "--train_ratio", default=0.95, type=float, help="Ratio of training data."
)
parser.add_argument(
    "--mf_factors",
    default=8,
    type=int,
    help="Number of factors for matrix factorization (latent space embedding dimension).",
)
parser.add_argument(
    "--mlp_factors",
    default=8,
    type=int,
    help="Number of factors for MLP layers (latent space embedding dimension).",
)
parser.add_argument(
    "--mlp_layers",
    default=[16, 8, 4],
    nargs="+",
    type=int,
    help="Number of units in each layer of MLP.",
)
parser.add_argument(
    "--dropout",
    default=0.2,
    type=float,
    help="Dropout rate for MLP layers.",
)
parser.add_argument("--weight_decay", default=1e-4, type=float, help="Weight decay.")
parser.add_argument("--learning_rate", default=1e-2, type=float, help="Learning rate.")
parser.add_argument(
    "--learning_rate_final", default=1e-5, type=float, help="Final learning rate."
)
parser.add_argument(
    "--save_dir", default="models", type=str, help="Directory to save models."
)
parser.add_argument(
    "--load_model",
    default=None,
    type=str,
    help="Load model weights from this file.",
)
parser.add_argument(
    "--evaluate",
    default=False,
    type=bool,
    help="Evaluate the model on the reclist file.",
)
parser.add_argument(
    "--evaluate_second",
    default=False,
    type=bool,
    help="Evaluate the model on the users 1000-1999 for the second competition round.",
)
parser.add_argument(
    "--reclist",
    default="data/input/reclist.npy",
    type=str,
    help="Path to the recommendation candidate list.",
)
parser.add_argument(
    "--output-dir",
    default="matrices",
    type=str,
    help="Artifact subdirectory for exported evaluation matrices.",
)
parser.add_argument(
    "--start_user_id",
    default=0,
    type=int,
    help="Start user id for recommendations.",
)
parser.add_argument("--patience", default=5, type=int, help="Early stopping patience.")
parser.add_argument("--negative_ratio", default=3, type=int, help="Negative ratio.")
parser.add_argument(
    "--max_norm", default=4.0, type=float, help="Max norm for embeddings."
)

class SaveBestModel:
    """Callback to save the best model weights during training based on a monitoring metric."""
    def __init__(
        self,
        args: argparse.Namespace,
        metric: str = "dev_auc",
    ):
        run_name = os.path.basename(args.logdir.rstrip(os.sep))
        self.save_dir = os.path.join("artifacts", args.save_dir, run_name)
        os.makedirs(self.save_dir, exist_ok=True)
        self.metric = metric
        self.best_score = float("-inf")
        self.patience = args.patience
        self.no_improvement_count = 0

    def __call__(self, module: npfl138.TrainableModule, epoch: int, logs: Dict[str, float]):
        score = logs.get(self.metric)

        if score is not None and score > self.best_score:
            self.best_score = score
            model_path = os.path.join(self.save_dir, "best_model.pth")
            module.save_weights(model_path)
            print(f"Saved best model with {self.metric}={score:.4f}")
            self.no_improvement_count = 0
        else:
            self.no_improvement_count += 1

        if self.no_improvement_count >= self.patience:
            print(f"Early stopping after {epoch} epochs with no improvement.")
            return npfl138.TrainableModule.STOP_TRAINING


class InteractionDataset(torch.utils.data.Dataset):
    """Generates user-item interaction pairs with dynamically sampled negatives."""
    def __init__(
        self, 
        data: np.ndarray, 
        user_positive_items: Dict[int, Set[int]], 
        num_items: int, 
        negative_ratio: int
    ):
        self.data = data
        self.user_positive_items = user_positive_items
        self.num_items = num_items
        self.negative_ratio = negative_ratio

    def __len__(self) -> int:
        return len(self.data) * (1 + self.negative_ratio)

    def __getitem__(self, idx: int) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        is_positive = idx % (1 + self.negative_ratio) == 0
        original_idx = idx // (1 + self.negative_ratio)

        user_id = int(self.data[original_idx, 0])

        if is_positive:
            item_id = int(self.data[original_idx, 1])
            target = 1.0
        else:
            positive_items = self.user_positive_items.get(user_id, set())
            while True:
                negative_item = np.random.randint(0, self.num_items)
                if negative_item not in positive_items:
                    item_id = negative_item
                    break
            target = 0.0

        return (
            torch.tensor(user_id, dtype=torch.long),
            torch.tensor(item_id, dtype=torch.long),
        ), torch.tensor(target, dtype=torch.float)


class NCFModel(npfl138.TrainableModule):
    """Neural Collaborative Filtering architecture marrying Generalized Matrix Factorization and MLP."""
    def __init__(
        self, args: argparse.Namespace, num_users: int, num_items: int
    ) -> None:
        super().__init__()

        # Generalized Matrix Factorization path
        self.user_embedding_mf = torch.nn.Embedding(
            num_users, args.mf_factors, max_norm=args.max_norm
        )
        self.item_embedding_mf = torch.nn.Embedding(
            num_items, args.mf_factors, max_norm=args.max_norm
        )
        self.dropout_mf = torch.nn.Dropout(args.dropout)

        # Multi-Layer Perceptron path
        self.user_embedding_mlp = torch.nn.Embedding(
            num_users, args.mlp_factors, max_norm=args.max_norm
        )
        self.item_embedding_mlp = torch.nn.Embedding(
            num_items, args.mlp_factors, max_norm=args.max_norm
        )
        self.dropout_mlp = torch.nn.Dropout(args.dropout)

        mlp_modules = []
        for i in range(len(args.mlp_layers)):
            in_features = args.mlp_factors * 2 if i == 0 else args.mlp_layers[i - 1]
            out_features = args.mlp_layers[i]
            mlp_modules.append(torch.nn.Linear(in_features, out_features))
            mlp_modules.append(torch.nn.ReLU())
            mlp_modules.append(torch.nn.Dropout(args.dropout))

        self.mlp_network = torch.nn.Sequential(*mlp_modules)
        self.output_layer = torch.nn.Linear(args.mlp_layers[-1] + args.mf_factors, 1)

    def forward(self, user_id: torch.Tensor, item_id: torch.Tensor) -> torch.Tensor:
        # GMF Path
        user_mf = self.user_embedding_mf(user_id)
        item_mf = self.item_embedding_mf(item_id)
        mf_output = self.dropout_mf(user_mf * item_mf)

        # MLP Path
        user_mlp = self.user_embedding_mlp(user_id)
        item_mlp = self.item_embedding_mlp(item_id)
        mlp_input = torch.cat([user_mlp, item_mlp], dim=1)
        mlp_output = self.mlp_network(mlp_input)

        # NeuMF (Concatenation)
        output = torch.cat([mf_output, mlp_output], dim=1)
        return torch.sigmoid(self.output_layer(output).squeeze(1))


def build_user_positive_items(data: np.ndarray, pickle_file: str) -> Dict[int, Set[int]]:
    """Loads or creates a lookup dictionary of known positive items per user for negative sampling."""
    if os.path.exists(pickle_file):
        print("Loading user positive items from pickle file...")
        with open(pickle_file, "rb") as f:
            return pickle.load(f)
            
    print("Counting user positive items...")
    user_positive_items = {}
    for user_id, item_id in data:
        user_id, item_id = int(user_id), int(item_id)
        user_positive_items.setdefault(user_id, set()).add(item_id)
        
    with open(pickle_file, "wb") as f:
        pickle.dump(user_positive_items, f)
        
    return user_positive_items


def main(args: argparse.Namespace) -> None:
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    # Dynamic logdir naming via parameters
    args.logdir = os.path.join(
        "artifacts",
        "runs",
        "{}-{}-{}".format(
            os.path.basename(globals().get("__file__", "notebook")),
            datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"),
            ",".join(
                (
                    "{}={}".format(re.sub("(.)[^_]*_?", r"\1", k), v)
                    for k, v in sorted(vars(args).items())
                    if k not in ["data_file", "reclist", "output_dir", "start_user_id", "evaluate", "load_model"]
                )
            ),
        ),
    )

    print("Loading data...")
    data = np.load(args.data_file)
    assert data.shape[1] == 2

    print("Preprocessing data...")
    # Safe indexing max determination
    num_users = int(np.max(data[:, 0])) + 1
    num_items = int(np.max(data[:, 1])) + 1

    model = NCFModel(args, num_users, num_items)

    # 1) Train flow
    if args.load_model is None:
        pickle_file = args.data_file.replace(".npy", "_user_items.pkl")
        user_positive_items = build_user_positive_items(data, pickle_file)

        print("Splitting data...")
        train_size = int(args.train_ratio * len(data))
        indices = np.random.permutation(len(data))
        train_indices, dev_indices = indices[:train_size], indices[train_size:]

        print("Creating datasets...")
        train_dataset = InteractionDataset(
            data[train_indices], user_positive_items, num_items, args.negative_ratio
        )
        dev_dataset = InteractionDataset(
            data[dev_indices], user_positive_items, num_items, args.negative_ratio
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True
        )
        dev_loader = torch.utils.data.DataLoader(
            dev_dataset, batch_size=args.batch_size
        )

        optimizer = torch.optim.AdamW(
            lr=args.learning_rate, params=model.parameters(), weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, len(train_loader) * args.epochs, eta_min=args.learning_rate_final
        )
        
        model.configure(
            optimizer=optimizer,
            scheduler=scheduler,
            loss=torch.nn.BCELoss(),
            metrics={
                "accuracy": torchmetrics.classification.BinaryAccuracy(),
                "precision": torchmetrics.classification.Precision(task="binary"),
                "recall": torchmetrics.classification.Recall(task="binary"),
                "auc": torchmetrics.classification.BinaryAUROC(),
            },
            logdir=args.logdir,
        )

        model.fit(
            train_loader,
            dev=dev_loader,
            epochs=args.epochs,
            log_graph=True,
            callbacks=[SaveBestModel(args)],
        )

    # 2) Load flow
    else:
        model.load_weights(args.load_model)

    # 3) Evaluation flows
    if args.evaluate_second or args.evaluate:
        model.eval()
        run_name = os.path.basename(args.logdir.rstrip(os.sep))
        output_dir = os.path.join("artifacts", args.output_dir, run_name)
        os.makedirs(output_dir, exist_ok=True)

    if args.evaluate_second:
        print("Evaluating phase 2 matrix...")
        user_ids = np.arange(1000, 2000)
        item_ids_tensor = torch.arange(0, num_items, dtype=torch.long, device=model.device)
        output_matrix = np.zeros((len(user_ids), num_items), dtype=np.float32)

        with torch.no_grad():
            for i, user_id in enumerate(user_ids):
                user_ids_tensor = torch.full(
                    (num_items,), user_id, dtype=torch.long, device=model.device
                )
                output_matrix[i] = model(user_ids_tensor, item_ids_tensor).cpu().numpy()

        np.save(os.path.join(output_dir, "output_matrix_phase2.npy"), output_matrix)

    if args.evaluate:
        print("Evaluating phase 1 reclist matrix...")
        reclist = np.load(args.reclist)
        output_matrix = np.zeros_like(reclist, dtype=np.float32)

        with torch.no_grad():
            for i, user_items in enumerate(reclist):
                user_id = i + args.start_user_id
                user_ids_tensor = torch.full(
                    (len(user_items),), user_id, dtype=torch.long, device=model.device
                )
                item_ids_tensor = torch.tensor(
                    user_items, dtype=torch.long, device=model.device
                )
                output_matrix[i] = model(user_ids_tensor, item_ids_tensor).cpu().numpy()

        np.save(os.path.join(output_dir, "output_matrix.npy"), output_matrix)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
