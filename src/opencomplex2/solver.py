"""Reconstruct atomic coordinates from local relative geometry using L-BFGS."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from .chemistry import AMINO_ACIDS
from .constants import DENSE_ATOMS, NUM_SLOTS
from .features import Features
from .parallel import PairGrid
from .prediction import Atom, Metrics, Prediction, export_atoms

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_POLY_GENS: dict[tuple[str, int], tuple[np.ndarray, ...]] = {
    ("T", 12): (
        np.diag([-1.0, -1.0, 1.0]),
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    ),
    ("O", 24): (
        np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    ),
    ("I", 60): (
        np.array([[_PHI - 1, _PHI, 1.0], [-_PHI, 1.0, 1.0 - _PHI], [-1.0, 1.0 - _PHI, _PHI]]) / 2.0,
        np.diag([-1.0, -1.0, 1.0]),
    ),
}


def _generate_rotation_group(generators: tuple[np.ndarray, ...]) -> np.ndarray:
    """Close a finite 3D rotation point group from 3x3 orthogonal matrix generators."""
    group = [np.eye(3, dtype=np.float64), *generators]
    keys = {tuple(np.round(g.ravel(), 5)) for g in group}
    idx = 0
    while idx < len(group):
        for j in range(idx + 1):
            for prod in (group[idx] @ group[j], group[j] @ group[idx]):
                k = tuple(np.round(prod.ravel(), 5))
                if k not in keys:
                    keys.add(k)
                    group.append(prod)
        idx += 1
    return np.stack(group, axis=0).astype(np.float32)


def _point_group_rotations(sym_type: str, c: int, device: torch.device) -> torch.Tensor | None:
    """Return (C, 3, 3) rotation matrices for compatible point groups C_n, D_n, T, O, I."""
    if sym_type == "C" and c % 60 != 0:
        ang = 2.0 * math.pi * torch.arange(c, device=device, dtype=torch.float32) / c
        rot = torch.zeros((c, 3, 3), device=device, dtype=torch.float32)
        rot[:, 0, 0] = rot[:, 1, 1] = torch.cos(ang)
        rot[:, 0, 1], rot[:, 1, 0], rot[:, 2, 2] = -torch.sin(ang), torch.sin(ang), 1.0
        return rot
    if sym_type == "D" and c >= 4 and c % 2 == 0 and c % 60 != 0:
        ang = (
            2.0 * math.pi * torch.arange(c // 2, device=device, dtype=torch.float32) / (c // 2)
        ).tile((2,))
        sgn = torch.where(torch.arange(c, device=device) < (c // 2), 1.0, -1.0)
        rot = torch.zeros((c, 3, 3), device=device, dtype=torch.float32)
        rot[:, 0, 0], rot[:, 0, 1] = torch.cos(ang), -torch.sin(ang)
        rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = torch.sin(ang) * sgn, torch.cos(ang) * sgn, sgn
        return rot
    if (sym_type, c) in _POLY_GENS:
        return torch.from_numpy(_generate_rotation_group(_POLY_GENS[(sym_type, c)])).to(device)
    return None


def _quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).view(*q.shape[:-1], 3, 3)


class _NaNLoss(FloatingPointError):
    """The loss for this start is undefined. Other starts can still converge."""


def _solve_single_start(
    target_xyzd: torch.Tensor,
    exists_mask: torch.Tensor,
    achiral_mask: torch.Tensor,
    single_atom: torch.Tensor,
    entity_id: torch.Tensor,
    rot_group: torch.Tensor,
    offset: float,
    grid: PairGrid,
) -> tuple[torch.Tensor, float]:
    """Fit positions and frames for a single point group and random start.

    Each rank optimizes all tokens, evaluating only its own pair tile.
    target_xyzd[i, j, atom] encodes the position and distance of an atom
    on token j in the frame of token i. exists_mask[j, atom] excludes
    unused slots. Achiral frames constrain distances alone.
    """
    n, c, device = grid.n, rot_group.shape[0], target_xyzd.device
    world = grid.mesh.size() if grid.mesh is not None else 1
    rows, cols = grid.rows, grid.cols
    ni, nj = target_xyzd.shape[:2]
    d_tilde = target_xyzd[..., 3:4].clamp_min(1e-8)
    target = torch.nan_to_num(target_xyzd / d_tilde * (5.0 * (1.0 / d_tilde - 1.0)))
    target_d = target[..., 3]

    base_w = (
        target_d.clamp_min(1.0).pow(-2)
        * exists_mask[None, cols]
        / (n * exists_mask.sum()).clamp_min(1.0)
    )
    if grid.rank == grid.peer:
        base_w[:, :, 0].diagonal().zero_()

    oriented = (1.0 - achiral_mask[rows])[:, None, None]
    same_entity = entity_id[rows, None] == entity_id[None, cols]
    ligand_weight = (
        1.0
        + 100.0
        * (single_atom[rows, None] & single_atom[None, cols] & same_entity).float()[..., None]
    )
    w_xyz = base_w * oriented * ligand_weight
    w_d = base_w * (0.5 * oriented + (1.0 - oriented)) * ligand_weight

    # Draw all three tensors on every rank, including the zero-offset shift.
    # Rank zero then supplies the shared initialization for optimization.
    with torch.enable_grad():
        shift = torch.randn(3, device=device, dtype=torch.float32) * offset
        base_coords = (
            torch.randn((n, DENSE_ATOMS, 3), device=device, dtype=torch.float32) + shift
        ).requires_grad_(True)
        base_quat = torch.randn((n, 4), device=device, dtype=torch.float32, requires_grad=True)
        if grid.mesh is not None:
            dist.broadcast(base_coords.detach(), 0)
            dist.broadcast(base_quat.detach(), 0)
        optimizer = torch.optim.LBFGS(
            [base_coords, base_quat], line_search_fn="strong_wolfe", max_iter=1000
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad(set_to_none=True)
            rot, origins = _quat_to_rotmat(base_quat[rows]), base_coords[:, 0]
            if c == 1:
                # Homogeneous coordinates apply all translations and rotations at once.
                points = F.pad(base_coords[cols].reshape(-1, 3), (0, 1), value=1.0)
                frames = torch.cat(
                    [rot, -(rot * origins[rows, None, :]).sum(-1, keepdim=True)], dim=-1
                )
                u_bar = (
                    torch.mm(frames.reshape(-1, 4), points.T)
                    .view(ni, 3, nj, DENSE_ATOMS)
                    .movedim(1, -1)
                )
                d_bar = torch.linalg.vector_norm(u_bar, dim=-1)
                pred_xyz = u_bar * torch.where(d_bar < 1e-8, d_bar / 1e-8, 1.0)[..., None]
                center = origins.mean(dim=0)
            else:
                # Aggregate over symmetry copies with inverse fourth-power weights.
                orbit = torch.einsum("gab,jmb->jgma", rot_group, base_coords)
                diff = orbit[None, cols] - origins[rows, None, None, None, :]
                r = torch.linalg.vector_norm(diff, dim=-1)
                w = (r + 1e-4).pow(-4.0)
                w = w / w.sum(dim=2, keepdim=True)
                d_bar = (r * w).sum(dim=2)
                u_bar = torch.einsum("iab,ijmb->ijma", rot, (diff * w[..., None]).sum(dim=2))
                pred_xyz = (
                    u_bar
                    / torch.linalg.vector_norm(u_bar, dim=-1, keepdim=True).clamp_min(1e-8)
                    * d_bar[..., None]
                )
                center = orbit[:, :, 0, :].mean(dim=(0, 1))

            loss = (
                w_xyz * (pred_xyz - target[..., :3]).square().sum(-1)
                + w_d * (d_bar - target_d).square()
            ).sum() + center.square().sum() / world
            if grid.mesh is not None:
                dist.all_reduce(loss.detach())
            if torch.isnan(loss):
                raise _NaNLoss("Solver NaN loss")
            loss.backward()
            if grid.mesh is not None:
                dist.all_reduce(base_coords.grad)
                dist.all_reduce(base_quat.grad)
            return loss

        # LBFGS.step reports the objective at entry. The last reported value
        # determines which start wins, without an extra closure evaluation.
        final_loss = math.inf
        for _ in range(10):
            final_loss = optimizer.step(closure).item()

    orbit_out = (
        base_coords.detach()[:, None]
        if c == 1
        else torch.einsum("gab,nmb->ngma", rot_group, base_coords.detach())
    )
    return orbit_out * exists_mask[:, None, :, None], final_loss


def _assign_symmetric_copies(
    coords: np.ndarray, motif_bonds: list[tuple[int, int, int, int]]
) -> tuple[np.ndarray, float]:
    """Match copies by shortest bond assignments, counting distances in [1, 2] Å.

    For each bond, skip the metric if either endpoint has only zero positions.
    A sample with no counted bonds receives a ratio of zero.
    """
    n, c, m, _ = coords.shape  # motif, symmetry copy, atom slot, xyz
    edges: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    adjacent: dict[int, list[int]] = {}
    all_bonds, valid_bonds = 0, 0

    for m1, m2, a1, a2 in motif_bonds:
        if m1 != m2:
            adjacent.setdefault(m1, []).append(m2)
            adjacent.setdefault(m2, []).append(m1)
        p1, p2 = coords[m1, :, a1, :], coords[m2, :, a2, :]
        dmat = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1)
        rows, cols = linear_sum_assignment(dmat)
        for r, col in zip(rows, cols, strict=True):
            edges.setdefault((m1, r, a1), []).append((m2, col, a2))
            edges.setdefault((m2, col, a2), []).append((m1, r, a1))
        if np.any(p1 != 0.0) and np.any(p2 != 0.0):
            dists = dmat[rows, cols]
            all_bonds += int(np.sum(dists >= 0.0))
            valid_bonds += int(np.sum((dists >= 1.0) & (dists <= 2.0)))

    valid_ratio = valid_bonds / max(all_bonds, 1)
    if c == 1:
        return coords, valid_ratio

    # Assign copy indices by visiting bonded motifs first. Within each motif
    # prefer the atom with the most already assigned neighbors. Preserve the
    # traversal and tie order because these determine exported chain identities.
    copy_index = np.full((n, c, m), -1, dtype=np.int32)
    visited, stack = set(), list(range(n))
    while stack:
        motif = stack.pop()
        if motif in visited:
            continue
        visited.add(motif)
        stack.extend(adjacent.get(motif, ()))
        assigned: set[int] = set()
        for _ in range(m):
            slot = max(
                (a for a in range(m) if a not in assigned),
                key=lambda a: sum(
                    copy_index[nb] != -1 for ci in range(c) for nb in edges.get((motif, ci, a), ())
                ),
            )
            assigned.add(slot)
            score = np.zeros((c, c), dtype=np.int32)
            for ci in range(c):
                for nb in edges.get((motif, ci, slot), ()):
                    if copy_index[nb] != -1:
                        score[ci, copy_index[nb]] += 1
            rows, cols = linear_sum_assignment(-score)
            copy_index[motif, rows, slot] = cols

    reordered = np.empty_like(coords)
    reordered[np.arange(n)[:, None, None], copy_index, np.arange(m)[None, None, :]] = coords
    return reordered, valid_ratio


def _starts(copies: int, device: torch.device) -> Iterator[tuple[str, torch.Tensor, float]]:
    """Try each compatible point group at three initial translation scales."""
    groups = ("C",) if copies == 1 else ("C", "D", "I", "O", "T")
    for symmetry in groups:
        rotations = _point_group_rotations(symmetry, copies, device)
        if rotations is not None:
            for offset in (0.0, 5.0, 10.0):
                yield symmetry, rotations, offset


def _solve(dense_xyzd: torch.Tensor, features: Features) -> tuple[torch.Tensor, float, str]:
    """Keep the lowest-loss start in full float32 precision on every rank."""
    best = None
    last_error = None
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for symmetry, rotations, offset in _starts(features["sym_multiplier"], dense_xyzd.device):
            try:
                coords, loss = _solve_single_start(
                    dense_xyzd,
                    features["dense_exists"],
                    features["achiral_mask"],
                    features["single_atom"],
                    features["entity_id"],
                    rotations,
                    offset,
                    features["grid"],
                )
            except _NaNLoss as exc:
                last_error = exc
                continue
            if best is None or loss < best[1]:
                best = coords, loss, symmetry
            if best[1] < 1e-8:
                break
    finally:
        torch.set_float32_matmul_precision(previous_precision)

    if best is None:
        raise RuntimeError("All structure solver starts failed") from last_error
    return best


def _ca_radius(atoms: tuple[Atom, ...], coordinates: NDArray[np.float32]) -> float | None:
    """Return the Cα radius of gyration in Å for a single protein chain."""
    if not atoms or atoms[0].chain_id != atoms[-1].chain_id:
        return None
    points = np.asarray(
        [
            xyz
            for atom, xyz in zip(atoms, coordinates, strict=True)
            if atom.atom_name == "CA" and atom.res_name in AMINO_ACIDS
        ]
    )
    if len(points) == 0:
        return None
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=-1).mean()))


def reconstruct(
    pred_x0: torch.Tensor,
    features: Features,
    *,
    request_seed: int,
    sample_index: int,
    sp_size: int,
    spread: int,
) -> Prediction | None:
    """Solve the shared structure and return one compact prediction on rank zero.

    pred_x0 is the local pair tile [row, column, 134 × 4] of relative geometry.
    Trim grid padding, gather the occupied atom slots and zero unused entries
    before fitting the full structure across all ranks.
    """
    grid = features["grid"]
    n_rows = len(features["atom_indices"][grid.rows])
    slots = features["atom_indices"][grid.cols]
    indices = slots.clamp_min(0)[None, :, :, None].expand(n_rows, -1, -1, 4)
    tile = pred_x0[:n_rows, : len(slots)].unflatten(-1, (NUM_SLOTS, 4))
    dense_xyzd = torch.gather(tile, 2, indices).mul_(
        features["dense_exists"][None, grid.cols, :, None]
    )

    best_coords, loss, symmetry = _solve(dense_xyzd, features)
    if grid.rank != 0:
        return None
    dense, valid_ratio = _assign_symmetric_copies(
        best_coords.cpu().numpy(), features["motif_bonds"]
    )
    atoms, coordinates = export_atoms(dense, features["asu_atoms"])
    return Prediction._create(
        request_seed=request_seed,
        sample_index=sample_index,
        sp_size=sp_size,
        spread=spread,
        n_tokens=features["n_tokens"],
        metrics=Metrics(
            solve_loss=float(loss),
            valid_bonds_ratio=float(valid_ratio),
            symmetry=symmetry,
            ca_rg=_ca_radius(atoms, coordinates),
        ),
        atoms=atoms,
        coordinates=coordinates,
        chains=tuple(features["chains"]) * features["sym_multiplier"],
    )
