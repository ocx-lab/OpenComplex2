"""Build atom and residue tokens, compress backbone runs, then pack model features."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import NamedTuple, TypeAlias, TypedDict

import numpy as np
import torch
from torch.distributed.device_mesh import DeviceMesh

from .chemistry import RES_TO_ID, RESIDUE_TEMPLATES, modified_template, parse_smiles
from .constants import DENSE_ATOMS, NUM_SLOTS, SLOT_SIZE
from .inputs import Complex, Ligand, Protein, expanded_chains
from .msa import Alignments, Entity, Track, sample_alignments
from .parallel import PairGrid

# Inclusive token range and the maximum number of tokens per motif.
_Interval: TypeAlias = tuple[int, int, int]


@dataclass
class _Token:
    kind: str
    type_id: int
    res_name: str
    res_idx: int
    chain_idx: int
    entity_id: int
    msa_col: int
    atoms: tuple[tuple[str, str, int, int], ...]  # name, element, export order, sparse slot
    intra_bonds: tuple[tuple[int, int], ...]
    achiral: bool = False


@dataclass(frozen=True)
class ChainInfo:
    """One output chain. Copies share a chemical entity even with separate MSA columns."""

    entity_id: int
    kind: str
    residues: tuple[str, ...]
    cyclic: bool


class AtomSite(NamedTuple):
    """Map one asymmetric-unit atom to a solver coordinate in every symmetry copy.

    The first two fields determine export order. Residue numbers start at one
    per chain and atom order starts at zero per residue. The token and slot
    are zero-based indices into the solver's dense coordinates.
    """

    res_id: int
    order: int
    res_name: str
    atom_name: str
    element: str
    token: int
    slot: int


class _AtomFeatures(TypedDict):
    """Map the model's sparse slots to dense solver slots. Both masks mark occupied slots with 1."""

    bonds: torch.Tensor  # [local row, local column] bond classes
    sparse_exists: torch.Tensor  # [motif, sparse slot]
    atom_indices: torch.Tensor  # [motif, dense slot] -> sparse slot or -1 for padding
    dense_exists: torch.Tensor  # [motif, dense slot]
    asu_atoms: list[list[AtomSite]]  # [chain][atom] in export order
    motif_bonds: list[tuple[int, int, int, int]]  # (motif i, motif j, slot i, slot j)
    chains: list[ChainInfo]


class Features(_AtomFeatures):
    """One sample shared by diffusion and reconstruction. Each motif is one network token.

    Both tau[motif, position] and the MSA tracks [row, motif, position] have
    two positions per motif. An absent second position is zero-padded.
    """

    grid: PairGrid
    n_tokens: int
    sym_multiplier: int
    tau: torch.Tensor
    count: torch.Tensor  # [motif] number of symmetry copies
    anchor_ch: torch.Tensor  # [motif] flattened distance channel of the first atom
    achiral_mask: torch.Tensor  # [motif] 1 keeps only distances in this reference frame
    single_atom: torch.Tensor  # [motif] true for a token representing one atom
    entity_id: torch.Tensor  # [motif]
    msa_paired: dict[str, torch.Tensor]
    msa_unpaired: dict[str, torch.Tensor]
    unpaired_mask: torch.Tensor  # [local row, global column] true within one MSA group


@dataclass
class _Graph:
    tokens: list[_Token] = field(default_factory=list)
    # Two tokens, their local atom indices, bond class and whether direction is symmetric.
    bonds: list[tuple[int, int, int, int, int, bool]] = field(default_factory=list)
    intervals: list[_Interval] = field(default_factory=list)
    chains: list[ChainInfo] = field(default_factory=list)

    def add_atoms(self, atoms, bonds, name, res_idx, chain_idx, entity_id, msa_col) -> None:
        """Modified residues and ligands contribute one token per heavy atom."""
        start = len(self.tokens)
        for order, (atom_name, element, type_id, achiral) in enumerate(atoms):
            atom = (atom_name, element, order, 0)
            self.tokens.append(
                _Token(
                    "atom",
                    type_id,
                    name,
                    res_idx,
                    chain_idx,
                    entity_id,
                    msa_col,
                    (atom,),
                    (),
                    achiral,
                )
            )
        self.bonds.extend((start + u, start + v, 0, 0, order, True) for u, v, order in bonds)

    def add_polymer(self, chain_idx: int, entity_id: int, entity: Entity, cyclic: bool) -> None:
        """Connect the tail of each residue to the head of the next one."""
        heads, tails = [], []
        for pos, name in enumerate(entity.residues):
            start = len(self.tokens)
            column = entity.columns.start + pos
            if name in RESIDUE_TEMPLATES:
                atoms, bonds, tail, head = RESIDUE_TEMPLATES[name]
                self.tokens.append(
                    _Token(
                        entity.kind,
                        RES_TO_ID[name],
                        name,
                        pos + 1,
                        chain_idx,
                        entity_id,
                        column,
                        atoms,
                        bonds,
                    )
                )
                heads.append((start, head))
                tails.append((start, tail))
            else:
                atoms, bonds, nitrogen, carbon = modified_template(name)
                self.add_atoms(atoms, bonds, name, pos + 1, chain_idx, entity_id, column)
                heads.append((start + nitrogen, 0))
                tails.append((start + carbon, 0))
        if cyclic:
            heads.append(heads[0])
        for (u, a), (v, b) in zip(tails, heads[1:], strict=False):
            both_atoms = self.tokens[u].kind == self.tokens[v].kind == "atom"
            self.bonds.append((u, v, a, b, 1, both_atoms))

    def add_intervals(self, start: int, max_size: int, cyclic: bool) -> None:
        """Single atoms and cyclic endpoints interrupt compressible backbone runs."""
        run, end = start, len(self.tokens) - 1
        for i in range(start, end + 1):
            if self.tokens[i].kind == "atom" or (cyclic and i in (start, end)):
                if run < i:
                    self.intervals.append((run, i - 1, max_size))
                self.intervals.append((i, i, 1))
                run = i + 1
        if run <= end:
            self.intervals.append((run, end, max_size))


def _tokenize(target: Complex, alignments: Alignments, smiles_rng: random.Random) -> _Graph:
    graph = _Graph()
    # Reuse the same stereochemistry across copies within this sample only.
    ligands = {}
    output_entities: dict[tuple[str, str, bool], int] = {}
    for chain_idx, chain in enumerate(expanded_chains(target)):
        start = len(graph.tokens)
        entity_id = alignments.chain_entities[chain_idx]
        entity = alignments.entities[entity_id]
        cyclic = isinstance(chain, Protein) and chain.cyclic
        # Model entities distinguish some copies for alignment and noise sampling.
        # Output entities group copies by molecular identity, independently of their MSAs.
        identity = chain.smiles if isinstance(chain, Ligand) else chain.sequence
        key = (chain.kind, identity, cyclic)
        output_id = output_entities.setdefault(key, len(output_entities) + 1)
        graph.chains.append(ChainInfo(output_id, chain.kind, entity.residues, cyclic))
        if isinstance(chain, Ligand):
            if chain.smiles not in ligands:
                ligands[chain.smiles] = parse_smiles(chain.smiles, smiles_rng.getrandbits(31))
            atoms, bonds = ligands[chain.smiles]
            graph.add_atoms(atoms, bonds, "UNL", 1, chain_idx, entity_id, entity.columns.start)
        else:
            graph.add_polymer(chain_idx, entity_id, entity, cyclic)
        graph.add_intervals(start, 2 if isinstance(chain, Protein) else 1, cyclic)
    return graph


def _compress(intervals: list[_Interval], budget: int) -> list[_Interval]:
    """Distribute a token budget across runs, preserving chain and residue order."""
    if sum(end - start + 1 for start, end, _ in intervals) <= budget:
        return [(i, i, size) for start, end, size in intervals for i in range(start, end + 1)]

    work = intervals.copy()
    random.shuffle(work)
    minimum = [(end - start + size) // size for start, end, size in work]
    maximum = [end - start + 1 for start, end, _ in work]
    min_left, max_left = sum(minimum), sum(maximum)
    strategy = random.choice((0, 1, 2, 3))
    motifs = []
    for index, (start, end, size) in enumerate(work):
        length = maximum[index]
        min_left -= minimum[index]
        max_left -= length
        if length == 1:
            motifs.append((start, end, size))
            budget -= 1
            continue
        # Reserve enough capacity for later runs, even for unattainable budgets.
        low = max(minimum[index], budget - max_left)
        high = max(min(length, budget - min_left), low)
        if strategy == 0:
            proportional = round(budget * minimum[index] / (min_left + minimum[index]))
            count = min(high, max(low, proportional))
        elif strategy == 1:
            count = random.randint(low, high)
        else:
            count = low if strategy == 2 else high
        budget -= count

        random_sizes = random.choice((0, 1)) == 0
        sizes = []
        for remaining in reversed(range(count)):
            lower = max(1, length - remaining * size)
            upper = min(size, length - remaining)
            if random_sizes:
                chosen = random.randint(lower, upper)
            else:
                chosen = min(upper, max(round(length / (remaining + 1)), lower))
            sizes.append(chosen)
            length -= chosen
        random.shuffle(sizes)
        for chosen in sizes:
            motifs.append((start, start + chosen - 1, size))
            start += chosen
    return sorted(motifs)


def _pack_atoms(
    graph: _Graph, motifs: list[_Interval], grid: PairGrid, device: torch.device
) -> _AtomFeatures:
    """Map between the model's 134 sparse slots and the solver's 32 dense slots per motif."""
    n_tokens = len(motifs)
    sparse_exists = torch.zeros((n_tokens, NUM_SLOTS), dtype=torch.float32)
    atom_indices = torch.full((n_tokens, DENSE_ATOMS), -1, dtype=torch.long)
    token_to_motif: list[tuple[int, int]] = [(-1, 0)] * len(graph.tokens)
    asu_atoms: list[list[AtomSite]] = [[] for _ in graph.chains]
    intra_bonds = []
    for motif, (start, end, max_size) in enumerate(motifs):
        stride = DENSE_ATOMS // max_size
        local_bonds = set()
        for pos, token in enumerate(graph.tokens[start : end + 1]):
            dense_base, sparse_base = pos * stride, pos * SLOT_SIZE
            token_to_motif[start + pos] = (motif, dense_base)
            for offset, (name, element, order, slot) in enumerate(token.atoms):
                dense = dense_base + offset
                sparse = 0 if token.kind == "atom" else sparse_base + slot
                atom_indices[motif, dense] = sparse
                sparse_exists[motif, sparse] = 1.0
                asu_atoms[token.chain_idx].append(
                    AtomSite(token.res_idx, order, token.res_name, name, element, motif, dense)
                )
            local_bonds.update((dense_base + u, dense_base + v) for u, v in token.intra_bonds)
        if start < end:
            local_bonds.add((2, stride + 1))  # Peptide C to the next residue's N.
        intra_bonds.extend((motif, motif, u, v) for u, v in local_bonds)
    for chain_atoms in asu_atoms:
        chain_atoms.sort()

    bond_classes = torch.zeros((n_tokens, n_tokens), dtype=torch.long)
    motif_bonds = []
    for u, v, atom_u, atom_v, order, both_atoms in graph.bonds:
        (i, offset_u), (j, offset_v) = token_to_motif[u], token_to_motif[v]
        if i == j:
            continue
        a, b = offset_u + atom_u, offset_v + atom_v
        bond_classes[i, j] = order
        bond_classes[j, i] = order + (0 if both_atoms else 3)
        motif_bonds.extend(((i, j, a, b), (j, i, b, a)))
    motif_bonds.extend(intra_bonds)
    bonds = bond_classes.to(device)
    if grid.mesh is not None:
        bonds = bonds[grid.i[:, None], grid.j]
    return {
        "bonds": bonds,
        "sparse_exists": sparse_exists.to(device),
        "atom_indices": atom_indices.to(device),
        "dense_exists": (atom_indices >= 0).float().to(device),
        "asu_atoms": asu_atoms,
        "motif_bonds": motif_bonds,
        "chains": graph.chains,
    }


def prepare_features(
    target: Complex,
    *,
    alignments: Alignments,
    compress_target: int | None,
    device: torch.device,
    smiles_rng: random.Random,
    mesh: DeviceMesh | None,
) -> Features:
    """Build one sample with up to two residue positions per motif."""
    graph = _tokenize(target, alignments, smiles_rng)
    paired, unpaired, group_ids = sample_alignments(alignments)
    tokens = graph.tokens
    motifs = _compress(graph.intervals, len(tokens) if compress_target is None else compress_target)
    n_tokens = len(motifs)
    grid = PairGrid(n_tokens, device, mesh)
    atom_features = _pack_atoms(graph, motifs, grid, device)
    first = [tokens[start] for start, _, _ in motifs]
    left = np.array([token.msa_col for token in first], dtype=np.int64)
    right = np.array([tokens[end].msa_col for _, end, _ in motifs], dtype=np.int64)
    has_second = np.array([int(end > start) for start, end, _ in motifs], dtype=np.int64)
    groups = torch.as_tensor(group_ids[left], device=device)

    def pack_msa(track: Track) -> dict[str, torch.Tensor]:
        def pack(array: np.ndarray) -> torch.Tensor:
            columns = np.stack([array[:, left], array[:, right] * has_second[None, :]], axis=-1)
            return torch.as_tensor(columns, device=device, dtype=torch.long)

        return {
            "msa": pack(track.letters),
            "ins": pack(track.insertions),
            "cmp": pack(track.matches),
            "seq": pack(track.letters[:1]),
        }

    residue_types = [
        (tokens[start].type_id, tokens[end].type_id if end > start else 0)
        for start, end, _ in motifs
    ]
    return {
        "grid": grid,
        "n_tokens": n_tokens,
        "sym_multiplier": target.sym,
        "tau": torch.tensor(residue_types, device=device, dtype=torch.long),
        "count": torch.full((n_tokens,), target.sym, device=device, dtype=torch.long),
        "anchor_ch": torch.tensor(
            [t.atoms[0][3] * 4 + 3 for t in first], device=device, dtype=torch.long
        ),
        "achiral_mask": torch.tensor(
            [float(t.achiral) for t in first], device=device, dtype=torch.float32
        ),
        "single_atom": torch.tensor(
            [t.kind == "atom" for t in first], device=device, dtype=torch.bool
        ),
        "entity_id": torch.tensor([t.entity_id for t in first], device=device, dtype=torch.long),
        "msa_paired": pack_msa(paired),
        "msa_unpaired": pack_msa(unpaired),
        "unpaired_mask": groups[grid.i, None] == groups[None, :],
        **atom_features,
    }
