import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from src.models.mlp import PureMLP
from src.models.delan import DeLaN, HybridDeLaN

# Настройка единого стиля графиков для отчета и презентации
plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def load_test_slice(npz_path: Path, train_ratio: float = 0.8):
    data = np.load(npz_path)
    n_train = int(len(data["q"]) * train_ratio)
    return {k: data[k][n_train:] for k in data.files}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(mse))
    return {"MSE": mse, "RMSE": rmse, "MAE": mae}


def evaluate_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT_DIR / "data"
    models_dir = ROOT_DIR / "models"
    plots_dir = ROOT_DIR / "assets" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Загружаем тестовые выборки
    free_test = load_test_slice(data_dir / "dataset_free.npz")
    contact_test = load_test_slice(data_dir / "dataset_contact.npz")

    # Инициализируем и загружаем веса моделей
    mlp = PureMLP(n_dof=2, hidden_dim=128).to(device)
    mlp.load_state_dict(torch.load(models_dir / "mlp_contact.pt", map_location=device, weights_only=True))
    mlp.eval()

    delan_free = DeLaN(n_dof=2, hidden_dim=128).to(device)
    delan_free.load_state_dict(torch.load(models_dir / "delan_free.pt", map_location=device, weights_only=True))
    delan_free.eval()

    delan_contact = DeLaN(n_dof=2, hidden_dim=128).to(device)
    delan_contact.load_state_dict(torch.load(models_dir / "delan_contact.pt", map_location=device, weights_only=True))
    delan_contact.eval()

    hybrid = HybridDeLaN(n_dof=2, hidden_dim=128, res_hidden_dim=128).to(device)
    hybrid.load_state_dict(torch.load(models_dir / "hybrid_contact.pt", map_location=device, weights_only=True))
    hybrid.eval()

    # Перевод в тензоры
    def to_t(arr):
        return torch.tensor(arr, dtype=torch.float32, device=device)

    # ==========================================================
    # ЭКСПЕРИМЕНТ 1: Свободное пространство (Консервативная среда)
    # ==========================================================
    qf, dqf, ddqf, tauf = to_t(free_test["q"]), to_t(free_test["dq"]), to_t(free_test["ddq"]), free_test["tau"]

    with torch.no_grad():
        pred_mlp_free = mlp(qf, dqf, ddqf).cpu().numpy()
        pred_delan_free = delan_free(qf, dqf, ddqf).cpu().numpy()
        pred_hybrid_free, _, pred_res_free = hybrid(qf, dqf, ddqf, return_parts=True)
        pred_hybrid_free = pred_hybrid_free.cpu().numpy()

        # Оценка полной механической энергии E = T + V внутри DeLaN
        T_delan, V_delan, E_delan = delan_free.energy(qf, dqf)
        T_hyb, V_hyb, E_hyb = hybrid.delan.energy(qf, dqf)

    print("\n================ ТАБЛИЦА 1: СВОБОДНОЕ ПРОСТРАНСТВО (FREE SPACE) ================")
    for name, pred in [
        ("Pure MLP (обучен на contact)", pred_mlp_free),
        ("Pure DeLaN (обучен на free)", pred_delan_free),
        ("Hybrid DeLaN+Res (обучен на contact)", pred_hybrid_free),
    ]:
        m = compute_metrics(tauf, pred)
        print(f"{name:38s} | MSE: {m['MSE']:.5f} | RMSE: {m['RMSE']:.5f} | MAE: {m['MAE']:.5f}")

    # ==========================================================
    # ЭКСПЕРИМЕНТ 2: Контакт со стенкой и трение
    # ==========================================================
    qc, dqc, ddqc, tauc = to_t(contact_test["q"]), to_t(contact_test["dq"]), to_t(contact_test["ddq"]), contact_test["tau"]

    with torch.no_grad():
        pred_mlp_cont = mlp(qc, dqc, ddqc).cpu().numpy()
        pred_delan_cont = delan_contact(qc, dqc, ddqc).cpu().numpy()
        pred_hybrid_cont, pred_cons_cont, pred_res_cont = hybrid(qc, dqc, ddqc, return_parts=True)
        pred_hybrid_cont = pred_hybrid_cont.cpu().numpy()
        pred_cons_cont = pred_cons_cont.cpu().numpy()
        pred_res_cont = pred_res_cont.cpu().numpy()

    print("\n================ ТАБЛИЦА 2: КОНТАКТ И ТРЕНИЕ (CONTACT) ================")
    for name, pred in [
        ("Pure MLP", pred_mlp_cont),
        ("Pure DeLaN", pred_delan_cont),
        ("Hybrid DeLaN + Residual", pred_hybrid_cont),
    ]:
        m = compute_metrics(tauc, pred)
        print(f"{name:38s} | MSE: {m['MSE']:.5f} | RMSE: {m['RMSE']:.5f} | MAE: {m['MAE']:.5f}")

    # ==========================================================
    # ПОСТРОЕНИЕ ГРАФИКОВ ДЛЯ ОТЧЕТА И ПРЕЗЕНТАЦИИ
    # ==========================================================
    dt = 0.002
    window = slice(0, 2500)  # Первые 5 секунд тестовой траектории
    t_axis = np.arange(2500) * dt

    # График 1: Сравнение предсказания моментов при контакте (Joint 1 & Joint 2)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for j in range(2):
        axes[j].plot(t_axis, tauc[window, j], label="Ground Truth (MuJoCo)", color="black", linewidth=1.8)
        axes[j].plot(t_axis, pred_delan_cont[window, j], label="Pure DeLaN", linestyle="--", color="tab:red", alpha=0.8)
        axes[j].plot(t_axis, pred_mlp_cont[window, j], label="Pure MLP", linestyle="-.", color="tab:blue", alpha=0.8)
        axes[j].plot(t_axis, pred_hybrid_cont[window, j], label="Hybrid DeLaN + Residual", color="tab:green", linewidth=1.5)
        axes[j].set_ylabel(f"Момент $\\tau_{j+1}$ (Н·м)")
        axes[j].legend(loc="upper right", ncol=2, fontsize=9)
    axes[0].set_title("Сравнение предсказания управляющих моментов при контакте со стенкой")
    axes[1].set_xlabel("Время (с)")
    plt.tight_layout()
    plt.savefig(plots_dir / "1_contact_torques_comparison.png")
    plt.close()

    # График 2: Физическая интерпретируемость — разложение сил внутри Hybrid DeLaN
    # В MuJoCo истинные неконсервативные моменты = -(tau_passive + tau_contact)
    true_noncons = -(contact_test["tau_passive"] + contact_test["tau_contact"])
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for j in range(2):
        axes[j].plot(t_axis, true_noncons[window, j], label="Истинные неконсервативные силы (трение + контакт)", color="black", linewidth=1.6)
        axes[j].plot(t_axis, pred_res_cont[window, j], label="Выход Residual-ветви $f_{res}(q, \\dot{q}, \\ddot{q})$", color="tab:orange", linestyle="--", linewidth=1.5)
        axes[j].set_ylabel(f"Неконс. момент {j+1} (Н·м)")
        axes[j].legend(loc="upper right")
    axes[0].set_title("Физическая декомпозиция: выделение неконсервативных сил ветвью Residual")
    axes[1].set_xlabel("Время (с)")
    plt.tight_layout()
    plt.savefig(plots_dir / "2_residual_decomposition.png")
    plt.close()

    # График 3: Восстановление полной механической энергии E = T + V в свободном пространстве
    E_true_free = free_test["energy_kin"][window] + free_test["energy_pot"][window]
    E_delan_np = E_delan.cpu().numpy()[window]
    E_hyb_np = E_hyb.cpu().numpy()[window]
    # Выравниваем константу потенциальной энергии (т.к. потенциал определен с точностью до константы)
    E_delan_aligned = E_delan_np - np.mean(E_delan_np) + np.mean(E_true_free)
    E_hyb_aligned = E_hyb_np - np.mean(E_hyb_np) + np.mean(E_true_free)

    plt.figure(figsize=(10, 4.5))
    plt.plot(t_axis, E_true_free, label="Истинная полная энергия $E = T + V$ (MuJoCo)", color="black", linewidth=1.8)
    plt.plot(t_axis, E_delan_aligned, label="Восстановленная энергия Pure DeLaN", linestyle="--", color="tab:blue")
    plt.plot(t_axis, E_hyb_aligned, label="Восстановленная энергия Hybrid DeLaN", linestyle="-.", color="tab:green")
    plt.title("Сохранение структуры полной механической энергии в свободном пространстве")
    plt.xlabel("Время (с)")
    plt.ylabel("Полная энергия E (Дж)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "3_energy_conservation.png")
    plt.close()

    # График 4: Сводная столбчатая диаграмма ошибок (RMSE)
    models_names = ["Pure MLP", "Pure DeLaN", "Hybrid DeLaN+Res"]
    rmse_free = [
        compute_metrics(tauf, pred_mlp_free)["RMSE"],
        compute_metrics(tauf, pred_delan_free)["RMSE"],
        compute_metrics(tauf, pred_hybrid_free)["RMSE"],
    ]
    rmse_cont = [
        compute_metrics(tauc, pred_mlp_cont)["RMSE"],
        compute_metrics(tauc, pred_delan_cont)["RMSE"],
        compute_metrics(tauc, pred_hybrid_cont)["RMSE"],
    ]

    x = np.arange(len(models_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 5))
    rects1 = ax.bar(x - width / 2, rmse_free, width, label="Свободное пространство (Free)", color="tab:cyan")
    rects2 = ax.bar(x + width / 2, rmse_cont, width, label="Контакт и трение (Contact)", color="tab:purple")

    ax.set_ylabel("RMSE предсказания моментов (Н·м)")
    ax.set_title("Сравнение точности моделей (меньше — лучше)")
    ax.set_xticks(x)
    ax.set_xticklabels(models_names)
    ax.legend()

    for rect in rects1 + rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(plots_dir / "4_metrics_summary_bar.png")
    plt.close()

    print(f"\nВсе 4 графика успешно сохранены в папку: {plots_dir}")


if __name__ == "__main__":
    evaluate_all()
