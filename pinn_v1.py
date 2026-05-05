"""
Physics-Informed Neural Network for 1-D Neutron Transport
==========================================================
Maps problem parameters → full scalar flux field φ(z) over 64 spatial points.
scalar_flux, max_flux, and total_leakage are derived from the flux field.
"""

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for WSL2 / headless environments

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPERCRITICAL_MESSAGE = "problem specifications lead to a supercritical system"

INPUT_FEATURES = [
    "sigma_t", "sigma_s", "nu_sigma_f",
    "domain_length", "anisotropy", "volumetric_src", "boundary_src",
]

N_SPATIAL = 64   # number of spatial points in the flux field
# Model output layout: indices 0..N_SPATIAL-1 = φ(z)  (leakage derived via FD)

DATA_DIR = "data"


# ---------------------------------------------------------------------------
# Differentiable inverse-scaler  
# ---------------------------------------------------------------------------
class TorchScaler:
    """Wraps a fitted sklearn StandardScaler as PyTorch tensors so that
    inverse_transform remains in the autograd graph."""

    def __init__(self, sklearn_scaler: StandardScaler, device: str = "cpu"):
        self.mean  = torch.tensor(sklearn_scaler.mean_,  dtype=torch.float32, device=device)
        self.scale = torch.tensor(sklearn_scaler.scale_, dtype=torch.float32, device=device)

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.mean

    def to(self, device: str) -> "TorchScaler":
        self.mean  = self.mean.to(device)
        self.scale = self.scale.to(device)
        return self


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class NeutronDataset(Dataset):
    """Holds scaled inputs + targets, and the raw inputs needed
    to evaluate the physics residual in physical units."""

    def __init__(
        self,
        X_scaled: np.ndarray,
        y_scaled: np.ndarray,
        X_raw:    np.ndarray,
    ):
        self.X     = torch.tensor(X_scaled, dtype=torch.float32)
        self.y     = torch.tensor(y_scaled, dtype=torch.float32)
        self.X_raw = torch.tensor(X_raw,    dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.X_raw[idx]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class NeutronPINN(nn.Module):
    """
    Fully-connected PINN with SiLU activations, optional residual connections,
    and Xavier weight initialisation.
    Input  : 7 problem parameters
    Output : [φ(z_0), …, φ(z_63)]  — shape (N, N_SPATIAL)

    Parameters
    ----------
    residual : bool
        When True, adds skip connections between every pair of hidden layers.
        Requires num_hidden to be even. Has no effect on checkpoint shape for
        num_hidden <= 4 without residual, so old checkpoints remain loadable
        when residual=False (the default).
    """

    def __init__(
        self,
        input_dim:  int  = 7,
        hidden_dim: int  = 256,
        output_dim: int  = N_SPATIAL,
        num_hidden: int  = 4,
        residual:   bool = False,
    ):
        super().__init__()
        self.residual     = residual
        self.input_layer  = nn.Linear(input_dim, hidden_dim)
        self.hidden       = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_hidden)]
        )
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.silu(self.input_layer(x))
        if self.residual:
            # Pair-wise skip connections: every two layers form a residual block
            for i in range(0, len(self.hidden), 2):
                h = torch.nn.functional.silu(self.hidden[i](x))
                if i + 1 < len(self.hidden):
                    h = torch.nn.functional.silu(self.hidden[i + 1](h))
                x = x + h          # residual add
        else:
            for layer in self.hidden:
                x = torch.nn.functional.silu(layer(x))
        return self.output_layer(x)


# ---------------------------------------------------------------------------
# Adaptive loss weighting 
# ---------------------------------------------------------------------------
class AdaptiveLossWeighter(nn.Module):
    """Learns one log-variance per loss term (data, physics, BC).
    Replaces fixed lambda_physics / lambda_bc with learned weights."""

    def __init__(self):
        super().__init__()
        # Initialised at 0 -> σ=1, precision=1 
        self.log_var = nn.Parameter(torch.zeros(3))

    def forward(
        self,
        data_loss: torch.Tensor,
        phys_loss: torch.Tensor,
        bc_loss:   torch.Tensor,
    ) -> torch.Tensor:
        prec = torch.exp(-self.log_var)           # 1/σ^2 for each term
        return (prec[0] * data_loss + 0.5 * self.log_var[0] +
                prec[1] * phys_loss + 0.5 * self.log_var[1] +
                prec[2] * bc_loss   + 0.5 * self.log_var[2])

    def effective_weights(self) -> torch.Tensor:
        """Returns current 1/σ² precisions for logging."""
        return torch.exp(-self.log_var).detach()


# ---------------------------------------------------------------------------
# Physics loss: 1-D diffusion equation residual
# ---------------------------------------------------------------------------
def neutron_balance_loss(
    pred_scaled: torch.Tensor,
    X_raw:       torch.Tensor,
    scaler_y:    TorchScaler,
) -> torch.Tensor:
    """
    Enforces the 1-D steady-state neutron diffusion equation pointwise:

    The second derivative d^2φ/dz^2 is approximated with second-order central
    finite differences on the N_SPATIAL-point uniform grid spanning [0, L].
    The residual is evaluated at the N_SPATIAL − 2 interior nodes.
    """
    pred = scaler_y.inverse_transform(pred_scaled)  # back to physical units

    # softplus ensures residual is evaluated on physically valid (positive) flux
    phi = nn.functional.softplus(pred[:, :N_SPATIAL])   # (batch, 64)

    sigma_t    = X_raw[:, 0]
    sigma_s    = X_raw[:, 1]
    nu_sigma_f = X_raw[:, 2]
    L          = X_raw[:, 3]
    anisotropy = X_raw[:, 4]
    Q          = X_raw[:, 5]

    sigma_a  = sigma_t - sigma_s
    sigma_tr = sigma_t - anisotropy * sigma_s
    D        = 1.0 / (3.0 * sigma_tr)              # (batch,)

    dz = L / (N_SPATIAL - 1)                        # grid spacing (batch,)

    # Second derivative via central differences at interior points (i = 1 … N-2)
    phi_im1 = phi[:, :-2]   # φ[i-1]
    phi_i   = phi[:, 1:-1]  # φ[i]
    phi_ip1 = phi[:, 2:]    # φ[i+1]

    # Broadcast scalars to (batch, N_SPATIAL-2)
    d2phi = (phi_im1 - 2.0 * phi_i + phi_ip1) / dz[:, None] ** 2

    residual = -D[:, None] * d2phi + (sigma_a - nu_sigma_f)[:, None] * phi_i - Q[:, None]

    return torch.mean(residual ** 2)


# ---------------------------------------------------------------------------
# Boundary condition loss: Marshak partial-current BCs
# ---------------------------------------------------------------------------
def boundary_condition_loss(
    pred_scaled: torch.Tensor,
    X_raw:       torch.Tensor,
    scaler_y:    TorchScaler,
) -> torch.Tensor:
    """
    Enforces Marshak (partial-current) boundary conditions at both ends of the
    slab.  The incoming partial current on each face equals boundary_src:

        J⁺(z=0) = φ[0]/4 − (D/2) · dφ/dz|₀  = J_in
        J⁻(z=L) = φ[-1]/4 + (D/2) · dφ/dz|_L = J_in

    Second-order one-sided finite differences are used for the boundary
    derivatives, consistent with the interior second-order central stencil:

        dφ/dz|₀  ≈ (−3φ[0] + 4φ[1] − φ[2])    / (2Δz)   (forward)
        dφ/dz|_L ≈ ( 3φ[-1] − 4φ[-2] + φ[-3])  / (2Δz)  (backward)
    """
    pred = scaler_y.inverse_transform(pred_scaled)
    # softplus ensures residual is evaluated on physically valid (positive) flux
    phi  = nn.functional.softplus(pred[:, :N_SPATIAL])   # (batch, 64)

    sigma_t    = X_raw[:, 0]
    sigma_s    = X_raw[:, 1]
    L          = X_raw[:, 3]
    anisotropy = X_raw[:, 4]
    J_in       = X_raw[:, 6]            # boundary_src

    sigma_tr = sigma_t - anisotropy * sigma_s
    D        = 1.0 / (3.0 * sigma_tr)  # (batch,)
    dz       = L / (N_SPATIAL - 1)

    half_D = D / 2.0                   # D/2, shape (batch,)

    # Second-order one-sided FD at each boundary
    dphi_dz_left  = (-3*phi[:, 0] + 4*phi[:, 1] - phi[:, 2])    / (2.0 * dz)
    dphi_dz_right = ( 3*phi[:,-1] - 4*phi[:,-2] + phi[:,-3])     / (2.0 * dz)

    # Left boundary (z=0): J+ = φ[0]/4 − (D/2)·dφ/dz|₀
    res_left  = phi[:, 0]  / 4.0 - half_D * dphi_dz_left  - J_in

    # Right boundary (z=L): J- = φ[-1]/4 + (D/2)·dφ/dz|_L
    res_right = phi[:, -1] / 4.0 + half_D * dphi_dz_right - J_in

    return torch.mean(res_left ** 2 + res_right ** 2)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _run_epoch(
    model:          NeutronPINN,
    loader:         DataLoader,
    scaler_y:       TorchScaler,
    lambda_physics: float,
    lambda_bc:      float,
    device:         str,
    optimizer:      torch.optim.Optimizer | None = None,
    weighter:       "AdaptiveLossWeighter | None" = None,
) -> tuple[float, float, float, float]:
    """Shared forward pass for train (optimizer supplied) and eval.
    Returns (data_loss, phys_loss, bc_loss, total_loss) averaged over batches."""
    training = optimizer is not None
    model.train(training)
    if weighter is not None:
        weighter.train(training)

    sum_data = sum_phys = sum_bc = sum_total = 0.0
    ctx = torch.enable_grad() if training else torch.no_grad()

    with ctx:
        for X, y, X_raw in loader:
            X, y, X_raw = X.to(device), y.to(device), X_raw.to(device)

            pred   = model(X)
            d_loss = nn.functional.mse_loss(pred, y)
            p_loss = neutron_balance_loss(pred, X_raw, scaler_y)
            b_loss = boundary_condition_loss(pred, X_raw, scaler_y)

            if weighter is not None:
                loss = weighter(d_loss, p_loss, b_loss)
            else:
                loss = d_loss + lambda_physics * p_loss + lambda_bc * b_loss

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            sum_data  += d_loss.item()
            sum_phys  += p_loss.item()
            sum_bc    += b_loss.item()
            sum_total += loss.item()

    n = len(loader)
    return sum_data / n, sum_phys / n, sum_bc / n, sum_total / n


def train_model(
    model:          NeutronPINN,
    train_loader:   DataLoader,
    val_loader:     DataLoader,
    scaler_y:       TorchScaler,
    *,
    epochs:         int   = 2500,
    lr:             float = 1e-3,
    lambda_physics: float = 0.1,
    lambda_bc:      float = 0.1,
    patience:       int   = 50,
    device:         str   = "cpu",
) -> tuple[NeutronPINN, "AdaptiveLossWeighter", dict]:
    """Train with AdamW + CosineAnnealingLR + adaptive loss weighting + early stopping.

    Returns (model, weighter, history).  History keys:
      train_data, train_phys, train_bc, train_total,
      val_data,   val_phys,   val_bc,   val_total
    each being a list of per-epoch values.
    """
    weighter  = AdaptiveLossWeighter().to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(weighter.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {k: [] for k in (
        "train_data", "train_phys", "train_bc", "train_total",
        "val_data",   "val_phys",   "val_bc",   "val_total",
    )}

    best_val          = float("inf")
    best_model_state  = None
    best_weight_state = None
    wait              = 0

    for epoch in range(1, epochs + 1):
        tr_d, tr_p, tr_b, tr_total  = _run_epoch(
            model, train_loader, scaler_y, lambda_physics, lambda_bc, device, optimizer, weighter
        )
        va_d, va_p, va_b, val_total = _run_epoch(
            model, val_loader, scaler_y, lambda_physics, lambda_bc, device, weighter=weighter
        )
        scheduler.step()

        history["train_data"].append(tr_d)
        history["train_phys"].append(tr_p)
        history["train_bc"].append(tr_b)
        history["train_total"].append(tr_total)
        history["val_data"].append(va_d)
        history["val_phys"].append(va_p)
        history["val_bc"].append(va_b)
        history["val_total"].append(val_total)

        if epoch % 50 == 0 or epoch == 1:
            w = weighter.effective_weights()
            print(
                f"Epoch {epoch:4d} | "
                f"Train  data={tr_d:.4e}  phys={tr_p:.4e}  bc={tr_b:.4e}  total={tr_total:.4e} | "
                f"Val    data={va_d:.4e}  phys={va_p:.4e}  bc={va_b:.4e}  total={val_total:.4e} | "
                f"w=[{w[0]:.3f},{w[1]:.3f},{w[2]:.3f}]"
            )

        if val_total < best_val:
            best_val          = val_total
            wait              = 0
            best_model_state  = {k: v.clone() for k, v in model.state_dict().items()}
            best_weight_state = {k: v.clone() for k, v in weighter.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        weighter.load_state_dict(best_weight_state)
    return model, weighter, history


# ---------------------------------------------------------------------------
# Resume training from a checkpoint
# ---------------------------------------------------------------------------
def resume_training(
    checkpoint_path: str,
    train_loader:    DataLoader,
    val_loader:      DataLoader,
    *,
    additional_epochs: int   = 1000,
    lr:                float = 1e-4,
    patience:          int   = 200,
    save_path:         str   = "neutron_pinn.pt",
    device:            str   = "cpu",
) -> tuple["NeutronPINN", "AdaptiveLossWeighter", dict]:
    """
    Continue training from a saved checkpoint without redoing prior epochs.

    If the checkpoint contains 'optimizer_state' and 'scheduler_state' (saved
    by a previous resume_training call), they are restored exactly.  Otherwise
    — e.g. for the original neutron_pinn.pt that only stores model weights —
    a fresh AdamW is created at the specified *lr* (default 1e-4, appropriate
    for fine-tuning after cosine annealing has wound down to ~0).

    The function saves an updated checkpoint to *save_path* when done.

    Returns (model, weighter, history_combined).
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Restore model architecture (falls back to defaults for old checkpoints)
    model_config = ckpt.get("model_config", {})
    model = NeutronPINN(**model_config).to(device)
    model.load_state_dict(ckpt["model_state"])

    # Restore adaptive loss weighter
    weighter = AdaptiveLossWeighter().to(device)
    weighter.load_state_dict(ckpt["weighter_state"])

    # Reconstruct TorchScaler for physics losses
    scaler_y_torch = TorchScaler.__new__(TorchScaler)
    scaler_y_torch.mean  = torch.tensor(ckpt["scaler_y_mean"],  dtype=torch.float32, device=device)
    scaler_y_torch.scale = torch.tensor(ckpt["scaler_y_scale"], dtype=torch.float32, device=device)

    all_params = list(model.parameters()) + list(weighter.parameters())
    optimizer  = torch.optim.AdamW(all_params, lr=lr, weight_decay=1e-4)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=additional_epochs)

    if ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])

    epoch_offset = ckpt.get("epoch", 0)
    prior_hist   = ckpt.get("history") or {k: [] for k in (
        "train_data", "train_phys", "train_bc", "train_total",
        "val_data",   "val_phys",   "val_bc",   "val_total",
    )}

    best_val          = float("inf")
    best_model_state  = None
    best_weight_state = None
    wait              = 0

    new_hist = {k: [] for k in prior_hist}

    for epoch in range(1, additional_epochs + 1):
        tr_d, tr_p, tr_b, tr_total  = _run_epoch(
            model, train_loader, scaler_y_torch, 0.1, 0.1, device, optimizer, weighter
        )
        va_d, va_p, va_b, val_total = _run_epoch(
            model, val_loader, scaler_y_torch, 0.1, 0.1, device, weighter=weighter
        )
        scheduler.step()

        new_hist["train_data"].append(tr_d)
        new_hist["train_phys"].append(tr_p)
        new_hist["train_bc"].append(tr_b)
        new_hist["train_total"].append(tr_total)
        new_hist["val_data"].append(va_d)
        new_hist["val_phys"].append(va_p)
        new_hist["val_bc"].append(va_b)
        new_hist["val_total"].append(val_total)

        abs_epoch = epoch_offset + epoch
        if epoch % 50 == 0 or epoch == 1:
            w = weighter.effective_weights()
            print(
                f"Epoch {abs_epoch:5d} | "
                f"Train  data={tr_d:.4e}  phys={tr_p:.4e}  bc={tr_b:.4e}  total={tr_total:.4e} | "
                f"Val    data={va_d:.4e}  phys={va_p:.4e}  bc={va_b:.4e}  total={val_total:.4e} | "
                f"w=[{w[0]:.3f},{w[1]:.3f},{w[2]:.3f}]"
            )

        if val_total < best_val:
            best_val          = val_total
            wait              = 0
            best_model_state  = {k: v.clone() for k, v in model.state_dict().items()}
            best_weight_state = {k: v.clone() for k, v in weighter.state_dict().items()}
            best_opt_state    = optimizer.state_dict()
            best_sch_state    = scheduler.state_dict()
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {abs_epoch}.")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        weighter.load_state_dict(best_weight_state)

    # Merge histories
    combined_hist = {k: prior_hist[k] + new_hist[k] for k in prior_hist}

    # Reconstruct sklearn-compatible scalers for the save payload
    from sklearn.preprocessing import StandardScaler as _SS
    sx = _SS(); sx.mean_ = ckpt["scaler_X_mean"]; sx.scale_ = ckpt["scaler_X_scale"]
    sy = _SS(); sy.mean_ = ckpt["scaler_y_mean"]; sy.scale_ = ckpt["scaler_y_scale"]

    torch.save(
        {
            "model_state":     model.state_dict(),
            "weighter_state":  weighter.state_dict(),
            "model_config":    model_config,
            "scaler_X_mean":   sx.mean_,
            "scaler_X_scale":  sx.scale_,
            "scaler_y_mean":   sy.mean_,
            "scaler_y_scale":  sy.scale_,
            "optimizer_state": best_opt_state if best_model_state is not None else optimizer.state_dict(),
            "scheduler_state": best_sch_state if best_model_state is not None else scheduler.state_dict(),
            "epoch":           epoch_offset + len(new_hist["train_total"]),
            "history":         combined_hist,
        },
        save_path,
    )
    print(f"Saved updated checkpoint → {save_path}")

    return model, weighter, combined_hist


# ---------------------------------------------------------------------------
# Supercriticality check  (1-group diffusion approximation)
# ---------------------------------------------------------------------------
def is_supercritical(
    sigma_t:       float,
    sigma_s:       float,
    nu_sigma_f:    float,
    domain_length: float,
    anisotropy:    float,
) -> bool:
    """
    Estimates k_eff for a bare 1-D slab using 1-group diffusion theory:

        σ_a  = σ_t − σ_s
        σ_tr = σ_t − μ- * σ_s        (μ-= anisotropy, mean scattering cosine)
        D    = 1 / (3 * σ_tr)
        B²   = (π / L)^2               (geometric buckling, bare slab)
        k_eff = νσ_f / (σ_a + D * B^2)

    Returns True when k_eff >= 1 (critical or supercritical).
    """
    sigma_a  = sigma_t - sigma_s
    sigma_tr = sigma_t - anisotropy * sigma_s

    if sigma_tr <= 0.0 or sigma_a <= 0.0:
        return True                       # pathological / definitely supercritical

    D     = 1.0 / (3.0 * sigma_tr)
    B2    = (np.pi / domain_length) ** 2
    denom = sigma_a + D * B2

    if denom <= 0.0:
        return True

    return (nu_sigma_f / denom) >= 1.0


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def predict(
    model:    NeutronPINN,
    inputs:   dict,
    scaler_X: StandardScaler,
    scaler_y: StandardScaler,
    device:   str = "cpu",
) -> dict | str:
    """
    Predict outputs for one set of problem parameters.

    Returns SUPERCRITICAL_MESSAGE if:
      • any input value is NaN, OR
      • the diffusion-theory k_eff >= 1, OR
      • the model produces NaN or non-physical (negative flux) output.

    Otherwise returns:
      {"flux_field": np.ndarray (64,), "scalar_flux": float,
       "max_flux": float, "total_leakage": float}
    """
    # NaN guard on inputs
    if any(np.isnan(v) for v in inputs.values()):
        return SUPERCRITICAL_MESSAGE

    # Physics-based criticality screen
    if is_supercritical(
        inputs["sigma_t"],
        inputs["sigma_s"],
        inputs["nu_sigma_f"],
        inputs["domain_length"],
        inputs["anisotropy"],
    ):
        return SUPERCRITICAL_MESSAGE

    model.eval()
    X = np.array([[inputs[k] for k in INPUT_FEATURES]], dtype=np.float32)
    X_sc = torch.tensor(scaler_X.transform(X), dtype=torch.float32, device=device)

    with torch.no_grad():
        pred_sc = model(X_sc).cpu().numpy()

    raw = scaler_y.inverse_transform(pred_sc)[0]           # shape (N_SPATIAL,)

    if np.any(np.isnan(raw)):
        return SUPERCRITICAL_MESSAGE

    # Enforce positivity with softplus (matches training-time constraint)
    flux_field = np.log1p(np.exp(raw.astype(np.float64))).astype(np.float32)

    # Derive total leakage from the flux field via Fick's law:
    #   J = -D dφ/dz,  total_leakage = J_out(z=0) + J_out(z=L)
    #                                 = D*(dφ/dz|_0 - dφ/dz|_L)
    L          = inputs["domain_length"]
    sigma_t    = inputs["sigma_t"]
    sigma_s    = inputs["sigma_s"]
    anisotropy = inputs["anisotropy"]
    dz         = L / (N_SPATIAL - 1)
    sigma_tr   = sigma_t - anisotropy * sigma_s
    D          = 1.0 / (3.0 * sigma_tr)
    dphi_dz_0  = (flux_field[1]  - flux_field[0])  / dz   # forward FD at z=0
    dphi_dz_L  = (flux_field[-1] - flux_field[-2]) / dz   # backward FD at z=L
    total_leakage = D * (dphi_dz_0 - dphi_dz_L)

    return {
        "flux_field":    flux_field,
        "scalar_flux":   float(flux_field.mean()),
        "max_flux":      float(flux_field.max()),
        "total_leakage": float(total_leakage),
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(
    train_npz:   str   = f"{DATA_DIR}/training/dataset.npz",
    test_npz:    str   = f"{DATA_DIR}/testing/dataset.npz",
    batch_size:  int   = 64,
    val_frac:    float = 0.15,
    random_seed: int   = 42,
) -> tuple:
    """
    Load training and test data from .npz files.

    Rows where any output is NaN are identified as supercritical and excluded
    from training.  scalar_flux is computed as the domain average of flux_fields.

    Returns
    -------
    train_loader, val_loader, test_loader,
    scaler_X (sklearn), scaler_y (sklearn),
    n_supercritical (int)
    """
    def _load_split(path: str) -> tuple[np.ndarray, np.ndarray, int]:
        d           = np.load(path, allow_pickle=True)
        X           = d["params"].astype(np.float32)
        flux_fields = d["flux_fields"].astype(np.float32)      # (N, 64)

        y = flux_fields                                         # (N, 64)

        nan_mask = np.isnan(y).any(axis=1)
        n_super  = int(nan_mask.sum())
        return X[~nan_mask], y[~nan_mask], n_super

    X_train_full, y_train_full, n_super_train = _load_split(train_npz)
    X_test,       y_test,       n_super_test  = _load_split(test_npz)

    print(
        f"[data] Training: {len(X_train_full)} valid, {n_super_train} supercritical excluded.\n"
        f"[data] Testing : {len(X_test)}  valid, {n_super_test}  supercritical excluded."
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_frac, random_state=random_seed
    )

    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train)

    def make_loader(X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        ds = NeutronDataset(
            scaler_X.transform(X),
            scaler_y.transform(y),
            X,                          # raw inputs for physics loss
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    return (
        make_loader(X_train, y_train, shuffle=True),
        make_loader(X_val,   y_val,   shuffle=False),
        make_loader(X_test,  y_test,  shuffle=False),
        scaler_X,
        scaler_y,
        n_super_train + n_super_test,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(42)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}\n")

    (
        train_loader, val_loader, test_loader,
        scaler_X, scaler_y, n_super,
    ) = load_data()

    print(f"[data] Total supercritical samples across both splits: {n_super}\n")

    MODEL_CONFIG   = {"num_hidden": 6, "residual": True}
    model          = NeutronPINN(**MODEL_CONFIG).to(DEVICE)
    scaler_y_torch = TorchScaler(scaler_y, device=DEVICE)

    model, weighter, history = train_model(
        model, train_loader, val_loader, scaler_y_torch,
        epochs=5000, lr=1e-3, patience=500, device=DEVICE,
    )

    # ── Loss curves ───────────────────────────────────────────────────────
    import matplotlib.pyplot as plt

    epochs_ran = range(1, len(history["train_total"]) + 1)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle("Training History", fontsize=13)

    for ax, train_key, val_key, title in zip(
        axes,
        ("train_total", "train_data", "train_phys", "train_bc"),
        ("val_total",   "val_data",   "val_phys",   "val_bc"),
        ("Total loss",  "Data loss",  "Physics loss", "BC loss"),
    ):
        ax.plot(epochs_ran, history[train_key], label="Train")
        ax.plot(epochs_ran, history[val_key],   label="Val",  linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE")
        ax.set_title(title)
        ax.legend()
        ax.set_yscale("log")

    plt.tight_layout()
    plt.savefig("loss_curves.png", dpi=150)
    print("Loss curves saved → loss_curves.png")
    plt.show()

    # ── Final test-set evaluation ──────────────────────────────────────────
    te_d, te_p, te_b, te_total = _run_epoch(
        model, test_loader, scaler_y_torch, 0.1, 0.1, DEVICE, weighter=weighter
    )
    w = weighter.effective_weights()
    print(
        f"\nTest | data_loss={te_d:.4e}  phys_loss={te_p:.4e}  bc_loss={te_b:.4e}  "
        f"total={te_total:.4e} | learned_weights=[{w[0]:.3f},{w[1]:.3f},{w[2]:.3f}]"
    )

    # ── Persist ───────────────────────────────────────────────────────────
    torch.save(
        {
            "model_state":    model.state_dict(),
            "weighter_state": weighter.state_dict(),
            "model_config":   MODEL_CONFIG,
            "scaler_X_mean":  scaler_X.mean_,
            "scaler_X_scale": scaler_X.scale_,
            "scaler_y_mean":  scaler_y.mean_,
            "scaler_y_scale": scaler_y.scale_,
            # Full training state for resume support
            "optimizer_state":  None,   # populated by resume_training() on next run
            "scheduler_state":  None,
            "epoch":            len(history["train_total"]),
            "history":          history,
        },
        "neutron_pinn.pt",
    )
    print("Saved → neutron_pinn.pt")

    # ── Example inference ─────────────────────────────────────────────────
    subcritical_params = {
        "sigma_t":        1.5,
        "sigma_s":        0.9,
        "nu_sigma_f":     0.1,
        "domain_length": 10.0,
        "anisotropy":     0.0,
        "volumetric_src": 1.0,
        "boundary_src":   0.1,
    }
    supercritical_params = {
        "sigma_t":        1.0,
        "sigma_s":        0.9,
        "nu_sigma_f":     1.5,      # high fission -> supercritical
        "domain_length": 50.0,
        "anisotropy":     0.0,
        "volumetric_src": 1.0,
        "boundary_src":   0.0,
    }

    print("\nSubcritical prediction :", predict(model, subcritical_params, scaler_X, scaler_y, DEVICE))
    print("Supercritical prediction:", predict(model, supercritical_params, scaler_X, scaler_y, DEVICE))
