import importlib.util
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler 

# import statement
_spec = importlib.util.spec_from_file_location("pinn_v1", "pinn_v1.py")
_mod  = importlib.util.module_from_spec(_spec)
sys.modules["pinn_v1"] = _mod
_spec.loader.exec_module(_mod)

NeutronPINN             = _mod.NeutronPINN
TorchScaler             = _mod.TorchScaler
neutron_balance_loss    = _mod.neutron_balance_loss
boundary_condition_loss = _mod.boundary_condition_loss
INPUT_FEATURES          = _mod.INPUT_FEATURES
N_SPATIAL               = _mod.N_SPATIAL
DATA_DIR                = _mod.DATA_DIR

CHECKPOINT = "neutron_pinn.pt"
TEST_NPZ   = f"{DATA_DIR}/testing/dataset.npz"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Load checkpoint
# ---------------------------------------------------------------------------
def load_checkpoint(path: str, device: str) -> tuple:
    ckpt = torch.load(path, map_location=device, weights_only=False)

    model_config = ckpt.get("model_config", {})
    model = NeutronPINN(**model_config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Reconstruct sklearn scalers from saved arrays
    scaler_X = StandardScaler()
    scaler_X.mean_  = ckpt["scaler_X_mean"]
    scaler_X.scale_ = ckpt["scaler_X_scale"]
    scaler_X.var_   = scaler_X.scale_ ** 2
    scaler_X.n_features_in_ = len(scaler_X.mean_)

    scaler_y = StandardScaler()
    scaler_y.mean_  = ckpt["scaler_y_mean"]
    scaler_y.scale_ = ckpt["scaler_y_scale"]
    scaler_y.var_   = scaler_y.scale_ ** 2
    scaler_y.n_features_in_ = len(scaler_y.mean_)

    scaler_y_torch = TorchScaler(scaler_y, device=device)

    return model, scaler_X, scaler_y, scaler_y_torch


# ---------------------------------------------------------------------------
# Load test data
# ---------------------------------------------------------------------------
def load_test_data(path: str) -> tuple:
    """
    Returns (X_raw, flux_fields, leakage, z_coords) for valid test samples.
      flux_fields : (N, 64)  true spatial flux at each z point
      leakage     : (N,)     true total leakage
      z_coords    : (64,)    normalised spatial positions [0, 1]
    """
    d           = np.load(path, allow_pickle=True)
    X           = d["params"].astype(np.float32)
    leakage     = d["total_leakage"].astype(np.float32)
    flux_fields = d["flux_fields"].astype(np.float32)
    z_coords    = d["z_coords_normalised"].astype(np.float32)

    nan_mask = np.isnan(flux_fields).any(axis=1) | np.isnan(leakage)
    print(f"[test] {(~nan_mask).sum()} valid samples, {nan_mask.sum()} supercritical excluded.")
    return X[~nan_mask], flux_fields[~nan_mask], leakage[~nan_mask], z_coords


# ---------------------------------------------------------------------------
# Flux profile comparison
# ---------------------------------------------------------------------------
def plot_flux_profiles(
    X_raw:        np.ndarray,
    flux_true:    np.ndarray,
    flux_pred:    np.ndarray,
    z_coords:     np.ndarray,
    n_samples:    int = 6,
    seed:         int = 0,
):
    """
    Randomly select n_samples test cases and plot the true vs. predicted scalar
    flux field φ(z) over the normalised domain [0, 1] for each.

    Also prints a summary table with per-sample MAE, RMSE, and MAPE on the
    flux field, alongside the input parameters.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_raw), size=min(n_samples, len(X_raw)), replace=False)
    idx = np.sort(idx)

    ncols = 3
    nrows = int(np.ceil(len(idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()
    fig.suptitle("NeutronPINN — Scalar Flux Field: True vs. Predicted", fontsize=13)

    for ax, i in zip(axes, idx):
        ft = flux_true[i]   # (64,)
        fp = flux_pred[i]   # (64,)

        mae  = float(np.mean(np.abs(ft - fp)))
        rmse = float(np.sqrt(np.mean((ft - fp) ** 2)))
        safe = np.abs(ft) > 1e-8
        mape = float(np.mean(np.abs((ft[safe] - fp[safe]) / ft[safe])) * 100)

        ax.plot(z_coords, ft, color="steelblue", linewidth=1.8, label="True")
        ax.plot(z_coords, fp, color="tomato",    linewidth=1.8, linestyle="--", label="Predicted")
        ax.fill_between(z_coords, ft, fp, alpha=0.15, color="grey")
        ax.set_xlabel("z / L  (normalised)")
        ax.set_ylabel("Scalar flux  φ(z)")
        ax.set_title(f"Sample {i}\nMAE={mae:.3g}  RMSE={rmse:.3g}  MAPE={mape:.1f}%")
        ax.legend(fontsize=8)

    # hide any unused axes
    for ax in axes[len(idx):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.savefig("flux_profiles.png", dpi=150)
    print("Flux profile comparison saved → flux_profiles.png")
    plt.show()

    # ── Summary table ─────────────────────────────────────────────────────
    header = f"{'Sample':<8}" + "".join(f"{f:>14}" for f in INPUT_FEATURES)
    header += f"{'MAE':>10}{'RMSE':>10}{'MAPE(%)':>10}"
    print(f"\n{header}")
    print("-" * len(header))
    for i in idx:
        ft = flux_true[i]
        fp = flux_pred[i]
        mae  = float(np.mean(np.abs(ft - fp)))
        rmse = float(np.sqrt(np.mean((ft - fp) ** 2)))
        safe = np.abs(ft) > 1e-8
        mape = float(np.mean(np.abs((ft[safe] - fp[safe]) / ft[safe])) * 100)
        row  = f"S{i:<7}" + "".join(f"{v:>14.4f}" for v in X_raw[i])
        row += f"{mae:>10.4f}{rmse:>10.4f}{mape:>10.2f}"
        print(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Device: {DEVICE}\n")

    model, scaler_X, scaler_y, scaler_y_torch = load_checkpoint(CHECKPOINT, DEVICE)
    X_raw, flux_true, leakage_true, z_coords = load_test_data(TEST_NPZ)

    # Scale inputs and run model
    X_sc = torch.tensor(scaler_X.transform(X_raw), dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        pred_sc = model(X_sc)

    flux_pred = scaler_y.inverse_transform(pred_sc.cpu().numpy())  # (N, 64)

    # Derive leakage via Fick's law finite differences 
    sigma_t    = X_raw[:, 0]
    sigma_s    = X_raw[:, 1]
    L          = X_raw[:, 3]
    anisotropy = X_raw[:, 4]
    dz         = L / (N_SPATIAL - 1)
    D          = 1.0 / (3.0 * (sigma_t - anisotropy * sigma_s))
    dphi_dz_0  = (flux_pred[:, 1]  - flux_pred[:, 0])  / dz
    dphi_dz_L  = (flux_pred[:, -1] - flux_pred[:, -2]) / dz
    leakage_pred = D * (dphi_dz_0 - dphi_dz_L)          # (N,)

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    flux_mae  = float(np.mean(np.abs(flux_true - flux_pred)))
    flux_rmse = float(np.sqrt(np.mean((flux_true - flux_pred) ** 2)))
    safe      = np.abs(flux_true) > 1e-8
    flux_mape = float(np.nanmean(np.abs((flux_true[safe] - flux_pred[safe]) / flux_true[safe])) * 100)

    leak_mae  = float(np.mean(np.abs(leakage_true - leakage_pred)))
    leak_rmse = float(np.sqrt(np.mean((leakage_true - leakage_pred) ** 2)))

    print(f"{'Output':<16} {'MAE':>12} {'RMSE':>12} {'MAPE (%)':>12}")
    print("-" * 54)
    print(f"{'flux_field':<16} {flux_mae:>12.4f} {flux_rmse:>12.4f} {flux_mape:>12.2f}")
    print(f"{'total_leakage':<16} {leak_mae:>12.4f} {leak_rmse:>12.4f} {'—':>12}")

    # ── Physics residual on test set ──────────────────────────────────────────
    X_raw_t = torch.tensor(X_raw, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        phys_loss = neutron_balance_loss(pred_sc, X_raw_t, scaler_y_torch)
        bc_loss   = boundary_condition_loss(pred_sc, X_raw_t, scaler_y_torch)
    print(f"\nNeutron balance MSE residual (test set): {phys_loss.item():.4e}")
    print(f"Boundary condition MSE residual (test set): {bc_loss.item():.4e}")

    # ── Flux profile comparison ───────────────────────────────────────────────
    plot_flux_profiles(X_raw, flux_true, flux_pred, z_coords, n_samples=6)
