"""FloydNetwork denoiser for ordered pairs of molecular tokens.

Pair features z have shape [local row, local column, c_z]. MSA features m
have shape [alignment row, global token, c_m]. With sequence parallelism
each process updates one square pair tile and gathers across the pivot axis.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .constants import GEOM_DIM
from .parallel import PairGrid

_Attention = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, float], Tensor]
_MSA_DIM = 512


def chunk_slices(n: int, chunk_size: int | None) -> tuple[slice, ...]:
    """Partition an axis into contiguous slices, retaining the final short tile."""
    chunk_size = chunk_size or n
    return tuple(slice(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size))


class Affine(nn.Module):
    """Apply learned scale and bias in float32 without mutating the input."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x.to(torch.float32, copy=True).mul_(self.weight).add_(self.bias).to(x.dtype)


class LayerNormFP32(nn.LayerNorm):
    def __init__(self, dim: int) -> None:
        super().__init__(dim, eps=1e-8)

    def forward(self, input: Tensor) -> Tensor:
        return super().forward(input.float()).to(input.dtype)


class FFN(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, dim * mult, bias=False)
        self.w2 = nn.Linear(dim * mult, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)))


class PairEmbedder(nn.Module):
    """Combine noisy pair geometry, bonds, token identities and sampling spread."""

    def __init__(self, c_z: int) -> None:
        super().__init__()
        self.geom_proj = nn.Linear(GEOM_DIM, c_z, bias=True)
        self.self_emb = nn.Embedding(2, c_z)
        self.bond_emb = nn.Embedding(32, c_z)
        self.type1_i = nn.Embedding(383, c_z)
        self.type1_j = nn.Embedding(383, c_z)
        self.type2_i = nn.Embedding(29, c_z)
        self.type2_j = nn.Embedding(29, c_z)
        self.count_i = nn.Embedding(64, c_z)
        self.count_j = nn.Embedding(64, c_z)
        self.spread_emb = nn.Embedding(64, c_z)

    def forward(
        self,
        x_t: Tensor,
        tau: Tensor,
        bonds: Tensor,
        count: Tensor,
        spread: int,
        out_dtype: torch.dtype,
        grid: PairGrid,
        chunk_size: int | None = None,
    ) -> Tensor:
        # tau holds up to two residue types per token. Spread is added once per pair.
        n, i, j = x_t.shape[0], grid.i, grid.j
        row_i = (
            self.type1_i(tau[:, 0])
            + self.type2_i(tau[:, 1])
            + self.count_i(count)
            + self.spread_emb.weight[spread]
        )
        col_j = self.type1_j(tau[:, 0]) + self.type2_j(tau[:, 1]) + self.count_j(count)
        z = torch.empty((n, n, row_i.shape[-1]), device=x_t.device, dtype=out_dtype)
        for si in chunk_slices(n, chunk_size):
            zi = self.geom_proj(x_t[si])
            zi.add_(self.self_emb((i[si, None] == j[None, :]).long()))
            zi.add_(self.bond_emb(bonds[si]))
            zi.add_(row_i[i[si], None]).add_(col_j[None, j])
            z[si] = zi.to(out_dtype)
        return z


class MSAInputEmbedder(nn.Module):
    """Embed both positions in each token from [sequence, token, position] tracks.

    The query row in seq broadcasts over all rows. Each position has its own
    vocabulary for residue identity, insertion count and match indicator.
    """

    def __init__(self, c_m: int = _MSA_DIM) -> None:
        super().__init__()
        self.msa = nn.Parameter(torch.zeros(2, 128, c_m))
        self.ins = nn.Parameter(torch.zeros(2, 33, c_m))
        self.cmp = nn.Parameter(torch.zeros(2, 2, c_m))
        self.seq = nn.Parameter(torch.zeros(2, 128, c_m))

    def forward(self, track: dict[str, Tensor], out_dtype: torch.dtype) -> Tensor:
        m, ins, cmp, seq = track["msa"], track["ins"], track["cmp"], track["seq"]
        out = (
            self.msa[0, m[..., 0]]
            + self.msa[1, m[..., 1]]
            + self.ins[0, ins[..., 0]]
            + self.ins[1, ins[..., 1]]
            + self.cmp[0, cmp[..., 0]]
            + self.cmp[1, cmp[..., 1]]
            + self.seq[0, seq[..., 0]]
            + self.seq[1, seq[..., 1]]
        )
        return out.to(out_dtype)


class MSACoupling(nn.Module):
    """Update the pair tile from an alignment and feed pair information back."""

    def __init__(self, c_z: int, c_m: int = _MSA_DIM, c_o: int = 64) -> None:
        super().__init__()
        self.opm_norm = LayerNormFP32(c_m)
        self.opm_a = nn.Linear(c_m, c_o, bias=False)
        self.opm_b = nn.Linear(c_m, c_o, bias=False)
        self.opm_out = nn.Linear(c_o * c_o, c_z, bias=False)

        self.wavg_norm_m = LayerNormFP32(c_m)
        self.wavg_norm_z = LayerNormFP32(c_z)
        self.wavg_v = nn.Linear(c_m, c_m, bias=False)
        self.wavg_gate = nn.Linear(c_z, c_m, bias=False)

        self.ffn_norm = LayerNormFP32(c_m)
        self.ffn = FFN(c_m)

    def add_outer_product_mean(
        self, m: Tensor, z: Tensor, grid: PairGrid, chunk_size: int | None = None
    ) -> None:
        # Average over alignment rows s, retaining both projection channels c and d.
        m_n = self.opm_norm(m)
        a, b = self.opm_a(m_n[:, grid.i]), self.opm_b(m_n[:, grid.j])
        del m_n
        for si in chunk_slices(z.shape[0], chunk_size):
            op = torch.einsum("sic,sjd->ijcd", a[:, si], b).div_(m.shape[0])
            z[si] += self.opm_out(op.flatten(-2))

    def update_msa(
        self,
        m: Tensor,
        z: Tensor,
        attn_bias: Tensor | None,
        grid: PairGrid,
        chunk_size: int | None = None,
    ) -> Tensor:
        # Each row chunk attends to all tokens j. For unpaired rows the
        # additive bias excludes tokens from other alignment groups.
        v = self.wavg_v(self.wavg_norm_m(m))
        m_out = m.new_empty((m.shape[0], grid.block, m.shape[2]))
        for si in chunk_slices(z.shape[0], chunk_size):
            logits = grid.gather(self.wavg_gate(self.wavg_norm_z(z[si])), axis=1, dim=1).float()
            if attn_bias is not None:
                logits.add_(attn_bias[si])
            m_out[:, si] = torch.einsum("sjc,ijc->sic", v, F.softmax(logits, dim=-2).to(v.dtype))
            del logits
        del v
        m_out = grid.gather(m_out, axis=0, dim=1).add_(m)
        for si in chunk_slices(m.shape[1], chunk_size):
            mi = m_out[:, si]
            mi.add_(self.ffn(self.ffn_norm(mi)))
        return m_out


def pivotal_attention_chunk(
    q: Tensor, k1: Tensor, k2: Tensor, v1: Tensor, v2: Tensor, scale: float
) -> Tensor:
    """Attend from each local pair (i, k) to both paths through every pivot j.

    h indexes heads and c indexes channels within a head. Normalize over the
    full pivot axis in float32, then return to the value dtype.
    """
    a = (
        torch.einsum("ikhc,ijhc->ikhj", q, k1) + torch.einsum("ikhc,jkhc->ikhj", q, k2)
    ).float() * scale
    w = F.softmax(a, dim=-1).to(v1.dtype)
    return (
        torch.einsum("ikhj,ijhc->ikhc", w, v1) + torch.einsum("ikhj,jkhc->ikhc", w, v2)
    ).flatten(-2)


class PivotalAttention(nn.Module):
    """Accumulate pivotal attention into the residual pair tile in place."""

    def __init__(self, c_z: int, head_dim: int = 64) -> None:
        super().__init__()
        self.heads = c_z // head_dim
        self.scale = 0.5 / math.sqrt(head_dim)
        self.q_proj = nn.Linear(c_z, c_z, bias=False)
        self.k1_proj = nn.Linear(c_z, c_z, bias=False)
        self.k2_proj = nn.Linear(c_z, c_z, bias=False)
        self.v1_proj = nn.Linear(c_z, c_z, bias=False)
        self.v2_proj = nn.Linear(c_z, c_z, bias=False)

    def forward(
        self,
        y: Tensor,
        grid: PairGrid,
        *,
        attn_fn: _Attention,
        chunk_size: int | None,
        online_qkv: bool,
        out: Tensor,
    ) -> None:
        n, h = y.shape[0], self.heads
        chunks = chunk_slices(n, chunk_size)

        def project(x: Tensor, proj: nn.Linear, axis: int) -> Tensor:
            # Gather j along the second axis in (i, j) and the first in (j, k).
            return grid.gather(proj(x).unflatten(-1, (h, -1)), axis, axis)

        if len(chunks) == 1 or not online_qkv:
            q = self.q_proj(y).view(n, n, h, -1)
            k1, v1 = project(y, self.k1_proj, 1), project(y, self.v1_proj, 1)
            k2, v2 = project(y, self.k2_proj, 0), project(y, self.v2_proj, 0)
            if len(chunks) == 1:
                out.add_(attn_fn(q, k1, k2, v1, v2, self.scale))
                return

            # Reuse full projections. Only the sliced inputs to attention need
            # contiguous storage, and j still spans the entire pivot axis.
            for si in chunks:
                k1_i, v1_i = k1[si], v1[si]
                for sk in chunks:
                    tile = attn_fn(
                        q[si, sk].contiguous(),
                        k1_i,
                        k2[:, sk].contiguous(),
                        v1_i,
                        v2[:, sk].contiguous(),
                        self.scale,
                    )
                    out[si, sk] += tile
                    del tile
            return

        # Online QKV keeps only projections for the current (i, k) tile.
        # Recompute the second leg for each new i chunk.
        for si in chunks:
            bi = si.stop - si.start
            k1_i = project(y[si], self.k1_proj, 1)
            v1_i = project(y[si], self.v1_proj, 1)
            for sk in chunks:
                yk, bk = y[:, sk].contiguous(), sk.stop - sk.start
                q_ik = self.q_proj(y[si, sk]).view(bi, bk, h, -1)
                k2_k, v2_k = project(yk, self.k2_proj, 0), project(yk, self.v2_proj, 0)
                del yk
                tile = attn_fn(q_ik, k1_i, k2_k, v1_i, v2_k, self.scale)
                del q_ik, k2_k, v2_k
                out[si, sk] += tile
                del tile
            del k1_i, v1_i


class FloydBlock(nn.Module):
    """Couple paired and unpaired MSAs, mix transposed pairs and apply attention."""

    def __init__(self, c_z: int, *, use_msa: bool) -> None:
        super().__init__()
        self.use_msa = use_msa
        if use_msa:
            self.msa_paired = MSACoupling(c_z)
            self.msa_unpaired = MSACoupling(c_z)
        self.transpose_proj = nn.Linear(c_z, c_z, bias=False)
        self.norm1 = Affine(c_z)
        self.attn = PivotalAttention(c_z)
        self.norm2 = Affine(c_z)
        self.ffn = FFN(c_z)

    def forward(
        self,
        z: Tensor,
        paired_msa: Tensor | None,
        unpaired_msa: Tensor | None,
        unpaired_bias: Tensor,
        grid: PairGrid,
        attn_fn: _Attention,
        *,
        chunk_size: int | None,
        online_qkv: bool,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        if self.use_msa:
            assert paired_msa is not None and unpaired_msa is not None
            self.msa_paired.add_outer_product_mean(paired_msa, z, grid, chunk_size)
            self.msa_unpaired.add_outer_product_mean(unpaired_msa, z, grid, chunk_size)
            paired_msa = self.msa_paired.update_msa(paired_msa, z, None, grid, chunk_size)
            unpaired_msa = self.msa_unpaired.update_msa(
                unpaired_msa, z, unpaired_bias, grid, chunk_size
            )

        n, z_t, y = z.shape[0], grid.transpose(z), torch.empty_like(z)
        for si in chunk_slices(n, chunk_size):
            y[si] = self.norm1(self.transpose_proj(z_t[si].contiguous()).add_(z[si]))
        del z_t
        self.attn(y, grid, attn_fn=attn_fn, chunk_size=chunk_size, online_qkv=online_qkv, out=z)
        del y
        for si in chunk_slices(n, chunk_size):
            z[si] += self.ffn(self.norm2(z[si]))
        return z, paired_msa, unpaired_msa


class OC2Denoiser(nn.Module):
    """Predict clean relative geometry from one noisy pair tile at a given time.

    Attribute names and module order determine checkpoint keys and the order
    of random draws during initialization.
    """

    def __init__(self, c_z: int = 1024, num_blocks: int = 32, msa_blocks: int = 8) -> None:
        super().__init__()
        self.c_z = c_z
        self.embedder = PairEmbedder(c_z)
        self.self_cond_proj = nn.Linear(1, c_z, bias=False)
        self.time_proj = nn.Linear(c_z, c_z, bias=False)
        self.msa_paired_emb = MSAInputEmbedder()
        self.msa_unpaired_emb = MSAInputEmbedder()
        self.blocks = nn.ModuleList(
            [FloydBlock(c_z, use_msa=(i < msa_blocks)) for i in range(num_blocks)]
        )
        self.head = nn.Linear(c_z, GEOM_DIM, bias=True)
        self.attn_fn = pivotal_attention_chunk

    @property
    def work_dtype(self) -> torch.dtype:
        return self.time_proj.weight.dtype

    def time_embedding(self, alpha_bar_t: Tensor) -> Tensor:
        dtype = self.work_dtype
        freqs = torch.arange(self.c_z // 2, device=alpha_bar_t.device, dtype=dtype)
        ab = alpha_bar_t.float().clamp(0.0, 1.0)
        s = torch.log10((ab + 1e-6) / (1.0 - ab + 1e-6)) / 60.0
        return self.time_proj(
            torch.cat([torch.sin(s * freqs), torch.cos(s * freqs)], dim=-1).to(dtype)
        )

    def forward(
        self,
        z: Tensor,
        anchor_distances: Tensor | None,
        time_embedding: Tensor,
        paired_track: dict[str, Tensor],
        unpaired_track: dict[str, Tensor],
        unpaired_bias: Tensor,
        grid: PairGrid,
        *,
        chunk_size: int | None,
        online_qkv: bool,
    ) -> Tensor:
        n = z.shape[0]
        if anchor_distances is not None:
            for si in chunk_slices(n, chunk_size):
                z[si] += self.self_cond_proj(anchor_distances[si].to(z.dtype))
        z.add_(time_embedding[None, None, :])
        paired_msa = self.msa_paired_emb(paired_track, z.dtype)
        unpaired_msa = self.msa_unpaired_emb(unpaired_track, z.dtype)
        for block in self.blocks:
            if not block.use_msa:
                paired_msa = unpaired_msa = None
            z, paired_msa, unpaired_msa = block(
                z,
                paired_msa,
                unpaired_msa,
                unpaired_bias,
                grid,
                self.attn_fn,
                chunk_size=chunk_size,
                online_qkv=online_qkv,
            )
        out = torch.empty((n, n, GEOM_DIM), device=z.device, dtype=z.dtype)
        for si in chunk_slices(n, chunk_size):
            out[si] = self.head(z[si])
        return out
