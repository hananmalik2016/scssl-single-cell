import argparse
import random
from pathlib import Path

import numpy as np
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train VICReg on preprocessed PBMC data.")
    parser.add_argument("--input-h5ad", type=Path, default=Path("data/pbmc_processed.h5ad"))
    parser.add_argument("--checkpoint-path", type=Path, default=Path("checkpoints/vicreg_pbmc.pt"))
    parser.add_argument("--out-embeddings", type=Path, default=Path("results/vicreg_embeddings.npy"))
    parser.add_argument("--hidden-dims", type=int, nargs=2, default=[512, 256])
    parser.add_argument("--repr-dim", type=int, default=64)
    parser.add_argument("--proj-dim", type=int, default=32)
    parser.add_argument("--mask-prob", type=float, default=0.2)
    parser.add_argument("--inv-weight", type=float, default=25.0)
    parser.add_argument("--var-weight", type=float, default=25.0)
    parser.add_argument("--cov-weight", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class VICReg(nn.Module):
    def __init__(self, in_dim: int, h1: int, h2: int, repr_dim: int, proj_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Linear(h2, repr_dim),
            nn.BatchNorm1d(repr_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(repr_dim, repr_dim),
            nn.ReLU(),
            nn.Linear(repr_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)
        z = self.projector(h)
        return h, z


def random_mask(x: torch.Tensor, mask_prob: float) -> torch.Tensor:
    keep = (torch.rand_like(x) >= mask_prob).to(x.dtype)
    return x * keep


def vicreg_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    inv_weight: float,
    var_weight: float,
    cov_weight: float,
):
    batch_size, num_features = z1.shape

    inv_loss = F.mse_loss(z1, z2)

    z1_c = z1 - z1.mean(dim=0)
    z2_c = z2 - z2.mean(dim=0)

    std_z1 = torch.sqrt(z1_c.var(dim=0) + 1e-4)
    std_z2 = torch.sqrt(z2_c.var(dim=0) + 1e-4)
    var_loss = 0.5 * (torch.mean(F.relu(1.0 - std_z1)) + torch.mean(F.relu(1.0 - std_z2)))

    cov_z1 = (z1_c.T @ z1_c) / (batch_size - 1)
    cov_z2 = (z2_c.T @ z2_c) / (batch_size - 1)
    off_diag = ~torch.eye(num_features, dtype=torch.bool, device=z1.device)
    cov_loss = (cov_z1[off_diag].pow(2).sum() + cov_z2[off_diag].pow(2).sum()) / num_features

    total_loss = inv_weight * inv_loss + var_weight * var_loss + cov_weight * cov_loss
    return total_loss, inv_loss, var_loss, cov_loss


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    adata = sc.read_h5ad(args.input_h5ad)
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
    dataset = TensorDataset(x_tensor)

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
    )
    eval_loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        drop_last=False,
    )

    model = VICReg(
        in_dim=x_tensor.shape[1],
        h1=args.hidden_dims[0],
        h2=args.hidden_dims[1],
        repr_dim=args.repr_dim,
        proj_dim=args.proj_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    n_batches = len(train_loader)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_sum = 0.0
        inv_sum = 0.0
        var_sum = 0.0
        cov_sum = 0.0

        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            v1 = random_mask(batch_x, args.mask_prob)
            v2 = random_mask(batch_x, args.mask_prob)

            _, z1 = model(v1)
            _, z2 = model(v2)
            loss, inv_loss, var_loss, cov_loss = vicreg_loss(
                z1, z2, args.inv_weight, args.var_weight, args.cov_weight
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_sum += loss.item()
            inv_sum += inv_loss.item()
            var_sum += var_loss.item()
            cov_sum += cov_loss.item()

        print(
            f"Epoch {epoch:02d}/{args.epochs} - "
            f"Total: {total_sum / n_batches:.6f} | "
            f"Inv: {inv_sum / n_batches:.6f} | "
            f"Var: {var_sum / n_batches:.6f} | "
            f"Cov: {cov_sum / n_batches:.6f}"
        )

    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "in_dim": int(x_tensor.shape[1]),
        },
        args.checkpoint_path,
    )

    model.eval()
    embeddings = []
    with torch.no_grad():
        for (batch_x,) in eval_loader:
            h = model.encoder(batch_x.to(device))
            embeddings.append(h.cpu().numpy())

    embeddings = np.concatenate(embeddings, axis=0).astype(np.float32)
    args.out_embeddings.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_embeddings, embeddings)

    print(f"Saved checkpoint: {args.checkpoint_path}")
    print(f"Saved embeddings: {args.out_embeddings} shape={embeddings.shape}")


if __name__ == "__main__":
    main()
