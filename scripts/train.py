import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from src.models.mlp import PureMLP
from src.models.delan import DeLaN, HybridDeLaN

def load_dataloaders(npz_path: Path, batch_size: int = 256, train_ratio: float = 0.8):
    data = np.load(npz_path)
    q = torch.tensor(data["q"], dtype=torch.float32)
    dq = torch.tensor(data["dq"], dtype=torch.float32)
    ddq = torch.tensor(data["ddq"], dtype=torch.float32)
    tau = torch.tensor(data["tau"], dtype=torch.float32)

    # Разбиваем последовательно по траекториям (без перемешивания до сплита, чтобы честно проверить генерализацию)
    n_train = int(len(q) * train_ratio)
    train_ds = TensorDataset(q[:n_train], dq[:n_train], ddq[:n_train], tau[:n_train])
    val_ds = TensorDataset(q[n_train:], dq[n_train:], ddq[n_train:], tau[n_train:])

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
    )

def train_model(model, train_loader, val_loader, epochs: int = 30, lr: float = 1e-3, res_reg: float = 0.0, save_path: Path = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    if isinstance(model, HybridDeLaN):
        # Бережем предобученную физику DeLaN (малый lr) и активно учим Residual
        optimizer = torch.optim.Adam([
            {"params": model.delan.parameters(), "lr": 1e-4},
            {"params": model.residual_net.parameters(), "lr": 2e-3},
        ])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
    criterion = nn.MSELoss()
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for q, dq, ddq, tau in train_loader:
            q, dq, ddq, tau = q.to(device), dq.to(device), ddq.to(device), tau.to(device)
            optimizer.zero_grad()

            if isinstance(model, HybridDeLaN):
                tau_pred, _, tau_res = model(q, dq, ddq, return_parts=True)
                loss = criterion(tau_pred, tau) + res_reg * torch.mean(torch.abs(tau_res))
            else:
                tau_pred = model(q, dq, ddq)
                loss = criterion(tau_pred, tau)

            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(q)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        for q, dq, ddq, tau in val_loader:
            q, dq, ddq, tau = q.to(device), dq.to(device), ddq.to(device), tau.to(device)
            tau_pred = model(q, dq, ddq)
            val_loss += criterion(tau_pred, tau).item() * len(q)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss and save_path is not None:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.5f} | Val MSE: {val_loss:.5f}")

    return best_val_loss

if __name__ == "__main__":
    torch.manual_seed(42)
    data_dir = ROOT_DIR / "data"
    models_dir = ROOT_DIR / "models"
    models_dir.mkdir(exist_ok=True)

    free_train, free_val = load_dataloaders(data_dir / "dataset_free.npz")
    contact_train, contact_val = load_dataloaders(data_dir / "dataset_contact.npz")

    print("\n--- 1. Обучение Pure MLP (Contact) ---")
    mlp = PureMLP(n_dof=2, hidden_dim=128)
    train_model(mlp, contact_train, contact_val, epochs=30, lr=1e-3, save_path=models_dir / "mlp_contact.pt")

    print("\n--- 2. Обучение чистого DeLaN (Free Space) ---")
    delan_free = DeLaN(n_dof=2, hidden_dim=128)
    train_model(delan_free, free_train, free_val, epochs=30, lr=2e-3, save_path=models_dir / "delan_free.pt")

    print("\n--- 3. Обучение чистого DeLaN (Contact — проверка деградации) ---")
    delan_contact = DeLaN(n_dof=2, hidden_dim=128)
    train_model(delan_contact, contact_train, contact_val, epochs=30, lr=2e-3, save_path=models_dir / "delan_contact.pt")

    print("\n--- 4. Обучение Hybrid DeLaN + Residual (Contact) ---")
    hybrid = HybridDeLaN(n_dof=2, hidden_dim=128, res_hidden_dim=128)
    hybrid.delan.load_state_dict(torch.load(models_dir / "delan_free.pt", weights_only=True))
    train_model(hybrid, contact_train, contact_val, epochs=45, res_reg=0.005, save_path=models_dir / "hybrid_contact.pt")

