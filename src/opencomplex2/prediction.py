"""Compact, CPU-only results and mmCIF export."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from ._atoms import Atom, AtomSite, ChainInfo
from .chemistry import RES_TO_ID
from .mmcif import chain_id, mmcif_lines
from .options import InferenceOptions

__all__ = ["Atom", "Metrics", "Prediction", "PredictionSummary"]


@dataclass(frozen=True)
class Metrics:
    """Reconstruction diagnostics.

    The selected solver start determines solve_loss and the point group
    family (symmetry). The fraction of unique covalent bonds with lengths
    in [1, 2] Å after copy assignment is valid_bonds_ratio, or zero if no
    bonds were counted. For a single chain,
    ca_rg gives the Cα radius of gyration in Å when available.
    """

    solve_loss: float
    valid_bonds_ratio: float
    symmetry: str
    ca_rg: float | None


class PredictionSummary(TypedDict):
    """One row of scalar sample metadata and reconstruction diagnostics."""

    request_seed: int
    sample_index: int
    sp_size: int
    spread: int
    n_tokens: int
    solve_loss: float
    valid_bonds_ratio: float
    symmetry: str
    ca_rg: float | None


@dataclass(frozen=True, eq=False, repr=False, kw_only=True, init=False)
class Prediction:
    """One structure returned by `Model.predict` or `Model.sample`.

    Attributes
    ----------
    request_seed, sample_index : int
        Request seed and zero-based sample index for recomputation.
    sp_size, spread, n_tokens : int
        Parallel grid width, active spread code and token count for this sample.
    sampling_options : InferenceOptions
        Options used by the sampler, including defaults.
    metrics : Metrics
        Reconstruction diagnostics for the selected solver start.
    atoms : tuple of Atom
        Atom identities in mmCIF row order. Each ligand chain follows the
        input SMILES heavy-atom order given by `Ligand.heavy_atom_names`.
    coordinates : ndarray
        Read-only float32 array of shape (n_atoms, 3) in Å before rounding.
        Row `i` describes `atoms[i]` and corresponds to mmCIF atom site `i + 1`.
    """

    request_seed: int
    sample_index: int
    sp_size: int
    spread: int
    n_tokens: int
    sampling_options: InferenceOptions
    metrics: Metrics
    atoms: tuple[Atom, ...]
    coordinates: NDArray[np.float32]
    _chains: tuple[ChainInfo, ...]

    def __init__(self) -> None:
        raise TypeError("Use Model.predict() or Model.sample() to obtain a Prediction")

    @classmethod
    def _create(
        cls,
        *,
        request_seed: int,
        sample_index: int,
        sp_size: int,
        spread: int,
        n_tokens: int,
        metrics: Metrics,
        atoms: tuple[Atom, ...],
        coordinates: NDArray[np.float32],
        chains: tuple[ChainInfo, ...],
        sampling_options: InferenceOptions,
    ) -> Prediction:
        result = object.__new__(cls)
        coordinates.setflags(write=False)
        object.__setattr__(result, "request_seed", request_seed)
        object.__setattr__(result, "sample_index", sample_index)
        object.__setattr__(result, "sp_size", sp_size)
        object.__setattr__(result, "spread", spread)
        object.__setattr__(result, "n_tokens", n_tokens)
        object.__setattr__(result, "sampling_options", sampling_options)
        object.__setattr__(result, "metrics", metrics)
        object.__setattr__(result, "atoms", atoms)
        object.__setattr__(result, "coordinates", coordinates)
        object.__setattr__(result, "_chains", chains)
        return result

    def __repr__(self) -> str:
        fields = ", ".join(f"{key}={value!r}" for key, value in self.summary().items())
        return f"Prediction({fields}, n_atoms={len(self.atoms)})"

    def summary(self) -> PredictionSummary:
        """Return a fresh dictionary suitable for a single JSON or CSV row."""
        return {
            "request_seed": self.request_seed,
            "sample_index": self.sample_index,
            "sp_size": self.sp_size,
            "spread": self.spread,
            "n_tokens": self.n_tokens,
            "solve_loss": self.metrics.solve_loss,
            "valid_bonds_ratio": self.metrics.valid_bonds_ratio,
            "symmetry": self.metrics.symmetry,
            "ca_rg": self.metrics.ca_rg,
        }

    @property
    def mmcif(self) -> str:
        """Render one PDBx/mmCIF data block in prediction atom order."""
        return "".join(mmcif_lines(self._chains, self.atoms, self.coordinates))

    def save_mmcif(self, path: str | PathLike[str], *, overwrite: bool = False) -> Path:
        """Stream coordinates to a local file, refusing to replace it by default."""
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean")
        destination = Path(path)
        with destination.open("w" if overwrite else "x", encoding="ascii", newline="\n") as stream:
            stream.writelines(mmcif_lines(self._chains, self.atoms, self.coordinates))
        return destination


def export_atoms(
    dense: NDArray[np.float32],
    asu_atoms: list[list[AtomSite]],
) -> tuple[tuple[Atom, ...], NDArray[np.float32]]:
    """Gather [token, symmetry copy, dense slot, xyz] into [atom, xyz] rows in Å.

    The asymmetric unit lists atoms in residue and chemical component order.
    Each global copy gets a fresh set of chain identifiers.
    """
    copies = dense.shape[1]
    count = copies * sum(len(chain) for chain in asu_atoms)
    coordinates = np.empty((count, 3), dtype=np.float32)
    atoms: list[Atom] = []
    for copy_index in range(copies):
        for chain_index, chain in enumerate(asu_atoms):
            asym_id = chain_id(copy_index * len(asu_atoms) + chain_index)
            for site in chain:
                coordinates[len(atoms)] = dense[site.token, copy_index, site.slot]
                hetero = not RES_TO_ID.get(site.res_name)
                atoms.append(
                    Atom(asym_id, site.res_id, site.res_name, site.atom_name, site.element, hetero)
                )
    return tuple(atoms), coordinates
