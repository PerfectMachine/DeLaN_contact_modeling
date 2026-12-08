import torch
import torch.nn as nn
import torch.nn.functional as F

class DeLaN(nn.Module):
    def __init__(self, n_dof: int = 2, hidden_dim: int = 128, min_diag: float = 1e-3):
        super().__init__()
        self.n_dof = n_dof
        self.min_diag = min_diag
        self.n_tril = n_dof * (n_dof + 1) // 2

        # Сеть для параметров матрицы инерции L(q) и потенциальной энергии V(q)
        self.shared_net = nn.Sequential(
            nn.Linear(n_dof, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
        )
        self.l_head = nn.Linear(hidden_dim, self.n_tril)
        self.v_head = nn.Linear(hidden_dim, 1)

        # Индексы для сборки нижнетреугольной матрицы
        self.tril_indices = torch.tril_indices(row=n_dof, col=n_dof, offset=0)

    def compute_mass_and_potential(self, q: torch.Tensor):
        batch_size = q.shape[0]
        h = self.shared_net(q)
        l_params = self.l_head(h)
        V = self.v_head(h).squeeze(-1)

        L = torch.zeros(batch_size, self.n_dof, self.n_dof, device=q.device, dtype=q.dtype)
        L[:, self.tril_indices[0], self.tril_indices[1]] = l_params

        # Гарантируем положительную диагональ для положительной определенности M(q)
        diag_idx = torch.arange(self.n_dof, device=q.device)
        L[:, diag_idx, diag_idx] = F.softplus(L[:, diag_idx, diag_idx]) + self.min_diag

        M = torch.bmm(L, L.transpose(1, 2))
        return M, V

    def forward(self, q: torch.Tensor, dq: torch.Tensor, ddq: torch.Tensor) -> torch.Tensor:
        # Включаем градиенты по q даже во время валидации (eval)
        with torch.enable_grad():
            q_req = q.detach().requires_grad_(True)
            M, V = self.compute_mass_and_potential(q_req)

            # Кинетическая энергия T = 0.5 * dq^T * M(q) * dq
            T = 0.5 * torch.einsum("bi,bij,bj->b", dq, M, dq)

            # Производная dT/dq и dV/dq (гравитация g(q))
            dT_dq = torch.autograd.grad(T.sum(), q_req, create_graph=True)[0]
            g_q = torch.autograd.grad(V.sum(), q_req, create_graph=True)[0]

            # Производная по времени dM/dt * dq для вычисления сил Кориолиса и центробежных сил
            M_dq = torch.bmm(M, dq.unsqueeze(-1)).squeeze(-1)
            dM_dt_dq = torch.zeros_like(dq)
            for i in range(self.n_dof):
                grad_i = torch.autograd.grad(M_dq[:, i].sum(), q_req, create_graph=True)[0]
                dM_dt_dq[:, i] = torch.sum(grad_i * dq, dim=-1)

            # Уравнение Эйлера — Лагранжа: M(q)*ddq + (dM/dt*dq - dT/dq) + g(q)
            M_ddq = torch.bmm(M, ddq.unsqueeze(-1)).squeeze(-1)
            c_q_dq = dM_dt_dq - dT_dq
            tau_cons = M_ddq + c_q_dq + g_q

        return tau_cons

    def energy(self, q: torch.Tensor, dq: torch.Tensor):
        M, V = self.compute_mass_and_potential(q)
        T = 0.5 * torch.einsum("bi,bij,bj->b", dq, M, dq)
        return T, V, T + V


class HybridDeLaN(nn.Module):
    def __init__(self, n_dof: int = 2, hidden_dim: int = 128, res_hidden_dim: int = 128):
        super().__init__()
        self.delan = DeLaN(n_dof=n_dof, hidden_dim=hidden_dim)
        
        # Residual-сеть с ReLU лучше аппроксимирует кусочно-гладкие функции (трение и удар о стенку)
        self.residual_net = nn.Sequential(
            nn.Linear(3 * n_dof, res_hidden_dim),
            nn.ReLU(),
            nn.Linear(res_hidden_dim, res_hidden_dim),
            nn.ReLU(),
            nn.Linear(res_hidden_dim, n_dof),
        )

    def forward(self, q: torch.Tensor, dq: torch.Tensor, ddq: torch.Tensor, return_parts: bool = False):
        tau_cons = self.delan(q, dq, ddq)
        tau_res = self.residual_net(torch.cat([q, dq, ddq], dim=-1))
        tau_total = tau_cons + tau_res
        
        if return_parts:
            return tau_total, tau_cons, tau_res
        return tau_total

