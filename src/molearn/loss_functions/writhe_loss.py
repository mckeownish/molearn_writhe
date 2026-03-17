"""Writhe-based topological loss for molearn protein structure generation.

Implements a differentiable writhe calculation (Gauss double integral, Rogen &
Fain 2003) and the universal power-law bound discovered from ~1000 ATLAS
trajectories:

    omega_MAX(tau) ~= a * tau^b,    b = 0.14 (universal)

This bound lets us:
  A) Penalise topologically implausible interpolated structures during training
     via a soft ReLU writhe loss.
  B) Assign a physical timescale to each step of a decoded transition path by
     inverting the power law.

References:
    Rogen & Fain, PNAS 100, 119-124 (2003) - writhe in protein structure
    Hu et al., Nature Physics 12, 171-174 (2016) - protein subdiffusive dynamics
    Wiggle package: github.com/mckeownish/Wiggle
"""

import numpy as np
import torch
import torch.nn as nn


# ── Universal constants ───────────────────────────────────────────────────────

UNIVERSAL_EXPONENT = 0.14         # b, universal across all proteins (std ~0.024)
DEFAULT_AMPLITUDE_CONST = 5.7     # C  in  a ~= C / N^(3/4)  (ATLAS fit, mean metric)
SELF_INTERSECTION_THRESHOLD = 0.5 # hard bound for a single |DeltaW_ij|


# ── Core differentiable writhe computation ───────────────────────────────────

def compute_writhe_matrix(coords):
    """Compute the pairwise writhe matrix for a batch of Cα backbone coordinates.

    Uses the Gauss double-integral formula with the spherical quadrilateral
    construction (Rogen & Fain, PNAS 2003). The implementation is fully
    differentiable in PyTorch; gradients flow back through all operations.

    Writhe W_ij between segment i and segment j measures the signed topological
    entanglement of the two backbone segments on the unit sphere.  Key properties:

    * Symmetric:  W_ij == W_ji
    * Bounded:    |W_ij| <= 0.5 for any smooth configuration
    * Zero for adjacent segments:  W_ij = 0 when |i - j| <= 1
    * Near-discontinuous (~+/-1 jump) at backbone self-intersection events

    Writhe is scale-invariant: all inter-atomic distances cancel through
    normalisation, so the result is identical in Angstrom, nm, or normalised
    coordinates.

    Args:
        coords: Cα coordinates, shape ``(B, N, 3)``.  Any unit or normalisation.

    Returns:
        Pairwise writhe matrix, shape ``(B, N-1, N-1)``, symmetric with the
        diagonal and first off-diagonal set to zero.
    """
    B, N, _ = coords.shape
    n_seg = N - 1

    if n_seg < 2:
        return coords.new_zeros(B, n_seg, n_seg)

    # Segment start / end points
    r1 = coords[:, :-1, :]  # (B, n_seg, 3)
    r2 = coords[:, 1:, :]   # (B, n_seg, 3)

    # Expand for all (i, j) pairwise combinations  →  (B, n_seg_i, n_seg_j, 3)
    r1i = r1.unsqueeze(2)   # (B, n_seg, 1, 3) – start of segment i
    r2i = r2.unsqueeze(2)   # (B, n_seg, 1, 3) – end   of segment i
    r1j = r1.unsqueeze(1)   # (B, 1, n_seg, 3) – start of segment j
    r2j = r2.unsqueeze(1)   # (B, 1, n_seg, 3) – end   of segment j

    eps = 1e-8

    def safe_normalize(v):
        return v / (torch.norm(v, dim=-1, keepdim=True) + eps)

    # Four unit displacement vectors (from j endpoints to i endpoints).
    # They form the vertices of the spherical quadrilateral in the order:
    #   e13 -> e14 -> e24 -> e23  (traversed consistently for sign)
    e13 = safe_normalize(r1i - r1j)  # (B, n_seg, n_seg, 3) : j_start → i_start
    e14 = safe_normalize(r1i - r2j)  #                       : j_end   → i_start
    e23 = safe_normalize(r2i - r1j)  #                       : j_start → i_end
    e24 = safe_normalize(r2i - r2j)  #                       : j_end   → i_end

    # Normals to the four sides of the spherical quadrilateral.
    # The sign of each dot product n_k . n_{k+1} encodes crossing handedness,
    # so the final sum naturally carries the writhe sign.
    n1 = safe_normalize(torch.linalg.cross(e13, e14))
    n2 = safe_normalize(torch.linalg.cross(e14, e24))
    n3 = safe_normalize(torch.linalg.cross(e24, e23))
    n4 = safe_normalize(torch.linalg.cross(e23, e13))

    def safe_arcsin(x):
        return torch.arcsin(x.clamp(-1.0 + 1e-7, 1.0 - 1e-7))

    # Signed solid angle Omega_ij of the spherical quadrilateral (radians).
    # Range: (-2*pi, 2*pi).
    omega = (safe_arcsin((n1 * n2).sum(-1))
             + safe_arcsin((n2 * n3).sum(-1))
             + safe_arcsin((n3 * n4).sum(-1))
             + safe_arcsin((n4 * n1).sum(-1)))

    # Writhe contribution W_ij = Omega_ij / (4*pi).  Range: (-0.5, 0.5).
    W = omega / (4.0 * torch.pi)

    # Zero out diagonal (i == j) and adjacent-segment pairs (|i - j| <= 1)
    # to avoid degenerate displacement vectors near self.
    idx = torch.arange(n_seg, device=coords.device)
    adj_mask = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1)) <= 1  # (n_seg, n_seg)
    W = W.masked_fill(adj_mask.unsqueeze(0), 0.0)

    # Symmetrise for numerical stability (W_ij == W_ji by construction).
    W = (W + W.transpose(1, 2)) * 0.5

    return W


# ── Loss module ───────────────────────────────────────────────────────────────

class WritheLoss(nn.Module):
    """Writhe-based topological loss for molearn protein structure generation.

    Penalises decoded structures along an interpolated latent path when their
    backbone writhe matrices change more than the physically plausible bound
    derived from the universal scaling law:

        omega_MAX(tau) ~= a * tau^b,    b = 0.14

    A step that violates this bound either contains a backbone self-intersection
    or represents a conformational change inaccessible on timescale ``tau_step``.

    The soft loss for a sequence of T decoded structures is::

        L_writhe = mean_{steps, pairs} ReLU(|DeltaW_ij| - threshold)

    where ``threshold = amplitude * tau_step^0.14``.

    Additionally provides:

    * ``implied_timescale(W1, W2)`` – physical timescale implied by a writhe change
    * ``path_timescale(path_coords)`` – total implied timescale for a transition
    * ``has_self_intersection(W1, W2)`` – hard crossing detection

    Example::

        loss_fn = WritheLoss(n_residues=150, tau_step=1.0)
        W = compute_writhe_matrix(ca_coords)   # (T, n_seg, n_seg)
        loss = loss_fn(ca_coords_sequence)     # (T, N_ca, 3) tensor

    Args:
        n_residues: number of Cα atoms (== number of residues) in the protein.
        amplitude: protein-specific amplitude *a* for the scaling law.  If
            ``None``, estimated from chain length alone via
            ``a ~= C / N^(3/4)`` with C = 5.7.
        tau_step: effective physical timescale (ns) per interpolation step.
            Larger values → looser bound.
    """

    UNIVERSAL_EXPONENT = UNIVERSAL_EXPONENT
    DEFAULT_AMPLITUDE_CONST = DEFAULT_AMPLITUDE_CONST
    SELF_INTERSECTION_THRESHOLD = SELF_INTERSECTION_THRESHOLD

    def __init__(self, n_residues, amplitude=None, tau_step=1.0):
        super().__init__()
        self.n_residues = int(n_residues)
        self.n_segments = self.n_residues - 1

        if amplitude is None:
            amplitude = self.DEFAULT_AMPLITUDE_CONST / (n_residues ** 0.75)
        self.amplitude = float(amplitude)
        self.tau_step = float(tau_step)
        self.threshold = self.amplitude * (tau_step ** self.UNIVERSAL_EXPONENT)

    # ── Main loss ──────────────────────────────────────────────────────────────

    def forward(self, coords_sequence):
        """Compute the mean writhe violation penalty for a sequence of structures.

        Args:
            coords_sequence: Cα coordinates, shape ``(T, N, 3)``.  T >= 2.

        Returns:
            Scalar loss tensor (zero when all writhe changes are within bound).
        """
        T = coords_sequence.shape[0]
        if T < 2:
            return coords_sequence.new_zeros(())

        W = compute_writhe_matrix(coords_sequence)      # (T, n_seg, n_seg)
        delta_W = torch.abs(W[1:] - W[:-1])            # (T-1, n_seg, n_seg)
        penalty = torch.relu(delta_W - self.threshold)
        return penalty.mean()

    # ── Writhe difference metrics ──────────────────────────────────────────────

    def omega_max(self, W1, W2):
        """Maximum absolute writhe change: omega_MAX = max_{i,j} |DeltaW_ij|."""
        return torch.max(torch.abs(W2 - W1))

    def omega_mean(self, W1, W2):
        """Mean absolute writhe change: omega_mu = mean_{i,j} |DeltaW_ij|."""
        return torch.mean(torch.abs(W2 - W1))

    def omega_sum(self, W1, W2):
        """Sum of absolute writhe changes: omega_Sigma = sum_{i,j} |DeltaW_ij|."""
        return torch.sum(torch.abs(W2 - W1))

    # ── Timescale estimation ───────────────────────────────────────────────────

    def implied_timescale(self, W1, W2):
        """Implied physical timescale (ns) for the conformational change W1 → W2.

        Inverts the scaling law::

            tau_implied = (omega_MAX / a)^(1 / b)

        where omega_MAX = max_{i,j} |DeltaW_ij|.

        Args:
            W1: writhe matrix of frame 1, shape ``(n_seg, n_seg)``.
            W2: writhe matrix of frame 2, shape ``(n_seg, n_seg)``.

        Returns:
            Scalar tensor: implied timescale in the same units as the amplitude
            calibration (ns when using ATLAS-calibrated amplitude).
        """
        w_max = self.omega_max(W1, W2)
        return (w_max / self.amplitude) ** (1.0 / self.UNIVERSAL_EXPONENT)

    def path_timescale(self, path_coords):
        """Total implied physical timescale for a decoded transition path.

        For each consecutive structure pair, inverts the scaling law to get the
        per-step implied timescale, then sums::

            tau_total = sum_i  (omega_MAX(i, i+1) / a)^(1/b)

        Shorter ``tau_total`` → more physically accessible transition.
        Use this to rank competing interpolated pathways.

        Args:
            path_coords: Cα coordinates, shape ``(T, N, 3)`` in nm.

        Returns:
            ``(tau_total, tau_per_step)`` where ``tau_total`` is a scalar
            tensor and ``tau_per_step`` has shape ``(T-1,)``.
        """
        W = compute_writhe_matrix(path_coords)   # (T, n_seg, n_seg)
        tau_steps = [
            self.implied_timescale(W[i], W[i + 1])
            for i in range(len(W) - 1)
        ]
        tau_per_step = torch.stack(tau_steps)
        return tau_per_step.sum(), tau_per_step

    # ── Hard intersection detection ────────────────────────────────────────────

    def has_self_intersection(self, W1, W2):
        """Detect backbone self-intersection between two conformations.

        Returns ``True`` if any pairwise writhe change exceeds 0.5 — the
        theoretical maximum for a single smooth conformational change.  Values
        above this threshold indicate a discontinuous topological event
        (backbone self-intersection).

        Args:
            W1: writhe matrix of frame 1, shape ``(n_seg, n_seg)``.
            W2: writhe matrix of frame 2, shape ``(n_seg, n_seg)``.

        Returns:
            bool – True if a self-intersection is detected.
        """
        return bool((torch.abs(W2 - W1) > self.SELF_INTERSECTION_THRESHOLD).any())

    # ── Amplitude calibration ──────────────────────────────────────────────────

    @classmethod
    def calibrate_amplitude(cls, omega_max_values, timescales_ns):
        """Fit protein-specific amplitude *a* from MD trajectory omega_MAX data.

        Given omega_MAX values at several lag times tau, fits::

            omega_MAX(tau) = a * tau^b,    b = 0.14 (fixed)

        using log-linear regression (fixed slope, floating intercept).

        Args:
            omega_max_values: mean omega_MAX at each lag time, array-like
                shape ``(n_tau,)``.
            timescales_ns: corresponding lag times in nanoseconds, array-like
                shape ``(n_tau,)``.

        Returns:
            Fitted amplitude *a* as a float.

        Example::

            # From a 100 ns trajectory, measure omega_MAX at 0.1, 1, 10 ns lags
            omegas = [0.012, 0.017, 0.024]
            taus   = [0.1, 1.0, 10.0]
            a = WritheLoss.calibrate_amplitude(omegas, taus)
        """
        b = cls.UNIVERSAL_EXPONENT
        log_tau = np.log(np.asarray(timescales_ns, dtype=float))
        log_omega = np.log(np.asarray(omega_max_values, dtype=float) + 1e-10)
        # Fixed slope b; fit intercept: log(omega) = log(a) + b * log(tau)
        log_a = float(np.mean(log_omega - b * log_tau))
        return float(np.exp(log_a))

    @classmethod
    def from_trajectory(cls, traj_coords_nm, dt_ns, n_tau=3,
                        tau_range=(0.1, 10.0), tau_step=1.0):
        """Construct a WritheLoss with amplitude calibrated from an MD trajectory.

        Computes omega_MAX at several lag times sampled from the trajectory and
        fits the protein-specific amplitude *a* via
        :meth:`calibrate_amplitude`.

        Args:
            traj_coords_nm: Cα coordinates in **nanometres**, shape
                ``(n_frames, N, 3)``.
            dt_ns: timestep between consecutive frames (ns).
            n_tau: number of lag times used for calibration.
            tau_range: ``(min_tau_ns, max_tau_ns)`` range of lag times.
            tau_step: effective timescale (ns) per interpolation step —
                passed to the returned :class:`WritheLoss`.

        Returns:
            :class:`WritheLoss` instance with calibrated amplitude.
        """
        n_frames, n_atoms, _ = traj_coords_nm.shape
        taus = np.geomspace(tau_range[0], tau_range[1], n_tau)
        omega_maxes = []

        for tau in taus:
            stride = max(1, int(round(tau / dt_ns)))
            if n_frames - stride <= 0:
                continue
            vals = cls._compute_omega_max_strided(traj_coords_nm, stride)
            if len(vals):
                omega_maxes.append(float(np.mean(vals)))

        if len(omega_maxes) < 2:
            # Not enough data – fall back to chain-length estimate
            return cls(n_residues=n_atoms, tau_step=tau_step)

        valid = [(t, o) for t, o in zip(taus[:len(omega_maxes)], omega_maxes) if o > 0]
        if len(valid) < 2:
            return cls(n_residues=n_atoms, tau_step=tau_step)

        taus_fit, omegas_fit = zip(*valid)
        amplitude = cls.calibrate_amplitude(omegas_fit, taus_fit)
        return cls(n_residues=n_atoms, amplitude=amplitude, tau_step=tau_step)

    @staticmethod
    def _compute_omega_max_strided(traj_coords, stride, batch_size=32):
        """Compute omega_MAX for all frame pairs separated by ``stride`` steps.

        Args:
            traj_coords: shape ``(n_frames, N, 3)`` numpy array.
            stride: lag in frames.
            batch_size: number of frame pairs processed per GPU/CPU batch.

        Returns:
            1-D numpy array of per-pair omega_MAX values.
        """
        n_frames = len(traj_coords)
        n_pairs = n_frames - stride
        coords_t = torch.as_tensor(traj_coords, dtype=torch.float32)
        omega_max_vals = []

        with torch.no_grad():
            for start in range(0, n_pairs, batch_size):
                end = min(start + batch_size, n_pairs)
                c1 = coords_t[start:end]                      # (B, N, 3)
                c2 = coords_t[start + stride:end + stride]    # (B, N, 3)
                W1 = compute_writhe_matrix(c1)                 # (B, n_seg, n_seg)
                W2 = compute_writhe_matrix(c2)
                delta = torch.abs(W2 - W1)                     # (B, n_seg, n_seg)
                per_frame_max = delta.flatten(1).max(dim=1).values  # (B,)
                omega_max_vals.extend(per_frame_max.tolist())

        return np.array(omega_max_vals)
