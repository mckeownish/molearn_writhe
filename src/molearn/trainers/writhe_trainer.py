"""Writhe_Physics_Trainer – molearn trainer with writhe topological constraints.

Extends :class:`Torch_Physics_Trainer` with a differentiable writhe loss that
penalises decoded structures along interpolated latent paths when consecutive
backbone writhe matrices change by more than the physically plausible bound:

    omega_MAX(tau) ~= a * tau^b,    b = 0.14 (universal)

Two complementary uses:

A) **Training** (soft constraint):
   ``prepare_writhe()`` calibrates the protein-specific bound and enables the
   writhe loss term during ``train_step`` / ``valid_step``.

B) **Path analysis** (post-training):
   ``compute_path_timescale()`` assigns a physical timescale to each step of a
   decoded latent path, enabling path ranking by physical plausibility.
   ``detect_self_intersections()`` flags backbone crossing events.

Total training loss::

    L = L_mse + scale * L_physics + lambda_writhe * L_writhe

Usage::

    trainer = Writhe_Physics_Trainer()
    trainer.set_data(data, batch_size=8, validation_split=0.1)
    trainer.prepare_physics()
    trainer.prepare_writhe(tau_step=1.0, lambda_writhe=0.1)
    trainer.set_autoencoder(AutoEncoder, out_points=data.dataset.shape[1])
    trainer.prepare_optimiser()
    trainer.run(epochs=200)

    # After training – analyse a decoded path:
    tau_total, tau_steps = trainer.compute_path_timescale(ca_path_coords_nm)
    crossings = trainer.detect_self_intersections(ca_path_coords_nm)
"""

import torch
from molearn.trainers.torch_physics_trainer import Torch_Physics_Trainer
from molearn.loss_functions.writhe_loss import WritheLoss, compute_writhe_matrix


class Writhe_Physics_Trainer(Torch_Physics_Trainer):
    """Molearn trainer combining physics and writhe topological constraints.

    Inherits bond/angle/torsion physics loss from
    :class:`~molearn.trainers.Torch_Physics_Trainer` and adds a differentiable
    writhe loss that enforces topological plausibility of interpolated structures.

    The writhe loss is computed on *decoded* Cα coordinates so that gradients
    flow back through the decoder, directly shaping the latent space geometry.

    See module docstring for full usage example.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.writhe_loss = None
        self.lambda_writhe = 0.1
        self.n_interpolation_points = 5

    # ── Setup ──────────────────────────────────────────────────────────────────

    def prepare_writhe(
        self,
        n_interpolation_points=5,
        lambda_writhe=0.1,
        tau_step=1.0,
        amplitude=None,
        traj_coords_nm=None,
        dt_ns=None,
    ):
        """Initialise the writhe loss and protein-specific topological bound.

        Must be called **after** :func:`~molearn.trainers.Trainer.set_data`
        (requires ``self.ca_idx`` and ``self.std``).

        The physical bound per interpolation step is::

            threshold = amplitude * tau_step^0.14

        Any consecutive pair of decoded structures whose writhe matrices differ
        by more than ``threshold`` in any element incurs a loss penalty.

        Args:
            n_interpolation_points: number of linearly spaced points sampled
                along each latent segment per training step.  More points give a
                denser topological constraint at higher computational cost.
                Typical values: 3–10.
            lambda_writhe: weight of the writhe loss relative to the MSE loss.
                Start around 0.1 and increase if topological violations persist.
                Setting to 0.0 disables the loss while retaining analysis methods.
            tau_step: effective physical timescale (ns) represented by one
                interpolation step.  Controls bound tightness:
                larger ``tau_step`` → looser bound.
            amplitude: protein-specific amplitude *a*.  If ``None``:

                * Use ``traj_coords_nm`` / ``dt_ns`` if provided (MD calibration).
                * Otherwise estimate from chain length: ``a ~= 5.7 / N^0.75``.

            traj_coords_nm: optional Cα trajectory in **nanometres**, shape
                ``(n_frames, N, 3)``, used to calibrate *a* from MD data.
            dt_ns: frame timestep (ns) — required when ``traj_coords_nm`` is set.
        """
        self.n_interpolation_points = int(n_interpolation_points)
        self.lambda_writhe = float(lambda_writhe)

        n_residues = int(self.ca_idx.shape[0])

        if traj_coords_nm is not None and dt_ns is not None:
            self.writhe_loss = WritheLoss.from_trajectory(
                traj_coords_nm, dt_ns, tau_step=tau_step
            )
        else:
            self.writhe_loss = WritheLoss(
                n_residues=n_residues,
                amplitude=amplitude,
                tau_step=tau_step,
            )

    # ── Core writhe step ───────────────────────────────────────────────────────

    def common_writhe_step(self, batch, latent):
        """Compute the writhe loss over interpolated paths in the mini-batch.

        For each adjacent pair ``(z_i, z_{i+1})`` in the current latent vectors,
        generates ``n_interpolation_points`` decoded structures along the linear
        latent path, extracts Cα coordinates, computes writhe matrices, and
        applies a ReLU penalty for consecutive writhe changes that exceed the
        physical bound.

        Gradients propagate back through the decoder so the writhe constraint
        directly influences the latent space geometry.

        Args:
            batch: normalised coordinates, shape ``(B, N_atoms, 3)``.
            latent: encoded vectors, shape ``(B, latent_dim)``.

        Returns:
            dict with key ``'writhe_loss'`` (scalar tensor).
        """
        n_pairs = len(batch) // 2
        if n_pairs < 1:
            return {'writhe_loss': latent.new_zeros(())}

        T = self.n_interpolation_points

        # Linear interpolation points: alphas in [0, 1]  →  (1, T, 1) broadcast
        alphas = torch.linspace(0.0, 1.0, T, device=latent.device, dtype=latent.dtype)
        ae = alphas.unsqueeze(0).unsqueeze(-1)   # (1, T, 1)

        z1 = latent[:-1:2]                       # (n_pairs, latent_dim)
        z2 = latent[1::2]                        # (n_pairs, latent_dim)
        z1e = z1.unsqueeze(1)                    # (n_pairs, 1, latent_dim)
        z2e = z2.unsqueeze(1)                    # (n_pairs, 1, latent_dim)

        # Interpolated latent vectors: (n_pairs, T, latent_dim)
        z_interp = (1.0 - ae) * z1e + ae * z2e
        z_flat = z_interp.reshape(n_pairs * T, -1)  # (n_pairs*T, latent_dim)

        # Decode and truncate to the correct number of atoms
        decoded = self.autoencoder.decode(z_flat)[:, :batch.size(1), :]  # (n_pairs*T, N, 3)

        # Extract Cα coordinates and un-normalise to physical units.
        # Writhe is scale-invariant, so the unit choice does not affect the
        # writhe values, but un-normalising keeps the amplitude calibration
        # in consistent physical units.
        ca_coords = decoded[:, self.ca_idx, :] * self.std  # (n_pairs*T, n_ca, 3)

        # Compute writhe matrices for all frames at once
        W = compute_writhe_matrix(ca_coords)     # (n_pairs*T, n_seg, n_seg)
        n_seg = W.shape[1]
        W = W.reshape(n_pairs, T, n_seg, n_seg)  # (n_pairs, T, n_seg, n_seg)

        # Penalise consecutive writhe changes that exceed the physical bound
        delta_W = torch.abs(W[:, 1:] - W[:, :-1])   # (n_pairs, T-1, n_seg, n_seg)
        penalty = torch.relu(delta_W - self.writhe_loss.threshold)
        writhe_loss = penalty.mean()

        return {'writhe_loss': writhe_loss}

    # ── Training and validation steps ─────────────────────────────────────────

    def train_step(self, batch):
        """Training step combining MSE, physics, and writhe losses.

        Total loss::

            L = L_mse + scale * L_physics + lambda_writhe * L_writhe

        where ``scale`` is computed inside a ``no_grad`` context so that the
        physics scaling does not interfere with gradients (matching the parent
        class behaviour).

        Args:
            batch: normalised coordinates, shape ``(B, N, 3)``.

        Returns:
            dict containing ``'loss'``, ``'mse_loss'``, ``'physics_loss'``,
            ``'bond_energy'``, ``'angle_energy'``, ``'torsion_energy'``, and
            (when writhe is enabled) ``'writhe_loss'``.
        """
        results = self.common_step(batch)
        results.update(self.common_physics_step(batch, self._internal['encoded']))

        with torch.no_grad():
            scale = self.psf * results['mse_loss'] / (results['physics_loss'] + 1e-5)

        if self.writhe_loss is not None:
            results.update(self.common_writhe_step(batch, self._internal['encoded']))
            writhe_term = self.lambda_writhe * results['writhe_loss']
        else:
            writhe_term = 0.0

        results['loss'] = results['mse_loss'] + scale * results['physics_loss'] + writhe_term
        return results

    def valid_step(self, batch):
        """Validation step logging MSE, physics, and writhe losses.

        Uses log-sum validation loss (matching parent class convention) with
        writhe added as an additive term::

            L_valid = log(L_mse) + psf * log(L_physics) + lambda_writhe * L_writhe

        Args:
            batch: normalised coordinates, shape ``(B, N, 3)``.

        Returns:
            dict containing ``'loss'``, ``'mse_loss'``, ``'physics_loss'``,
            ``'bond_energy'``, ``'angle_energy'``, ``'torsion_energy'``, and
            (when writhe is enabled) ``'writhe_loss'``.
        """
        results = self.common_step(batch)
        results.update(self.common_physics_step(batch, self._internal['encoded']))

        if self.writhe_loss is not None:
            results.update(self.common_writhe_step(batch, self._internal['encoded']))
            writhe_term = self.lambda_writhe * results['writhe_loss']
        else:
            writhe_term = 0.0

        results['loss'] = (
            torch.log(results['mse_loss'])
            + self.psf * torch.log(results['physics_loss'])
            + writhe_term
        )
        return results

    # ── Path analysis utilities ────────────────────────────────────────────────

    def compute_path_timescale(self, path_coords):
        """Compute the implied physical timescale for a decoded transition path.

        For each consecutive pair of Cα structures along the path, inverts the
        universal scaling law to get the per-step implied timescale::

            tau_step_i = (omega_MAX(i, i+1) / a)^(1 / b)

        and sums them to give the total implied transition timescale::

            tau_total = sum_i  tau_step_i

        **Shorter** ``tau_total`` ↔ more physically accessible transition.
        Use this to rank competing interpolated paths decoded from the latent
        space.

        Args:
            path_coords: Cα coordinates in nm, shape ``(T, N, 3)``.
                Must have T >= 2.

        Returns:
            ``(tau_total, tau_per_step)`` where ``tau_total`` is a scalar
            tensor and ``tau_per_step`` has shape ``(T-1,)``, both in ns
            (assuming ATLAS-calibrated amplitude).

        Raises:
            RuntimeError: if ``prepare_writhe()`` has not been called.
        """
        if self.writhe_loss is None:
            raise RuntimeError(
                "Call prepare_writhe() before compute_path_timescale()."
            )
        return self.writhe_loss.path_timescale(path_coords)

    def detect_self_intersections(self, path_coords):
        """Detect backbone self-intersections along a decoded path.

        Returns a boolean tensor of length T-1 indicating which consecutive
        structure pairs contain a topological crossing event, defined as any
        pairwise writhe change exceeding 0.5 (the theoretical maximum for a
        single smooth conformational change).

        Args:
            path_coords: Cα coordinates in nm, shape ``(T, N, 3)``.

        Returns:
            Boolean tensor of shape ``(T-1,)`` — ``True`` at index *i* means a
            self-intersection is detected between structures *i* and *i+1*.

        Raises:
            RuntimeError: if ``prepare_writhe()`` has not been called.
        """
        if self.writhe_loss is None:
            raise RuntimeError(
                "Call prepare_writhe() before detect_self_intersections()."
            )
        with torch.no_grad():
            W = compute_writhe_matrix(path_coords)   # (T, n_seg, n_seg)
        crossings = [
            self.writhe_loss.has_self_intersection(W[i], W[i + 1])
            for i in range(len(W) - 1)
        ]
        return torch.tensor(crossings)

    def score_path(self, path_coords):
        """Summarise topological quality of a decoded path.

        Combines timescale estimation and self-intersection detection into a
        single diagnostic dictionary, useful for comparing candidate paths.

        Args:
            path_coords: Cα coordinates in nm, shape ``(T, N, 3)``.

        Returns:
            dict with keys:

            * ``'tau_total'``: total implied transition timescale (ns, scalar).
            * ``'tau_per_step'``: per-step timescales, shape ``(T-1,)``.
            * ``'self_intersections'``: boolean mask, shape ``(T-1,)``.
            * ``'n_intersections'``: int — number of crossing events detected.
            * ``'max_omega_max'``: largest single-step omega_MAX value.
        """
        if self.writhe_loss is None:
            raise RuntimeError("Call prepare_writhe() before score_path().")

        with torch.no_grad():
            W = compute_writhe_matrix(path_coords)   # (T, n_seg, n_seg)

        tau_steps, tau_per_step = [], []
        crossings = []
        omega_maxes = []

        for i in range(len(W) - 1):
            tau_i = self.writhe_loss.implied_timescale(W[i], W[i + 1])
            tau_steps.append(tau_i)
            tau_per_step.append(tau_i)
            crossings.append(self.writhe_loss.has_self_intersection(W[i], W[i + 1]))
            omega_maxes.append(self.writhe_loss.omega_max(W[i], W[i + 1]).item())

        tau_per_step_t = torch.stack(tau_per_step)
        crossings_t = torch.tensor(crossings)

        return {
            'tau_total': tau_per_step_t.sum(),
            'tau_per_step': tau_per_step_t,
            'self_intersections': crossings_t,
            'n_intersections': int(crossings_t.sum().item()),
            'max_omega_max': float(max(omega_maxes)) if omega_maxes else 0.0,
        }
