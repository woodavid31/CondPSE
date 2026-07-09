from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def scatter_add_rows(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.zeros(dim_size, src.size(1), device=src.device, dtype=src.dtype)
    out.index_add_(0, index, src)
    return out


def _scatter_add_rows_3d(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    E, K, D = src.shape
    idx = index.view(E, 1).expand(E, K).reshape(E * K)
    flat = src.reshape(E * K, D)
    out = torch.zeros(dim_size * K, D, device=src.device, dtype=src.dtype)
    out.index_add_(0, idx + (torch.arange(K, device=src.device).repeat(E) * dim_size), flat)
    return out.view(K, dim_size, D).transpose(0, 1).contiguous()


def edge_index_from_sparse(S: torch.Tensor) -> torch.Tensor:
    S = S.coalesce()
    return S.indices()


def apply_poly(S: torch.Tensor, Z: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    coeff_n = coeff / (coeff.norm() + 1e-8)
    H = coeff_n[0] * Z
    Pz = Z
    for i in range(1, coeff_n.numel()):
        Pz = torch.sparse.mm(S, Pz) if S.is_sparse else (S @ Pz)
        H = H + coeff_n[i] * Pz
    return H


class GraphNormKF(nn.Module):
    """
    Per-graph normalization for H: [N,K,D] using batch: [N].
    Kept for compatibility; not used by default.
    """
    def __init__(self, K: int, D: int, eps: float = 1e-5, affine: bool = True, per_filter: bool = True):
        super().__init__()
        self.eps = float(eps)
        self.affine = bool(affine)
        self.per_filter = bool(per_filter)

        if self.affine:
            if self.per_filter:
                self.gamma = nn.Parameter(torch.ones(1, K, D))
                self.beta = nn.Parameter(torch.zeros(1, K, D))
            else:
                self.gamma = nn.Parameter(torch.ones(1, 1, D))
                self.beta = nn.Parameter(torch.zeros(1, 1, D))

    def forward(self, H: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        N, K, D = H.shape
        if batch.numel() == 0:
            return H

        G = int(batch.max().item()) + 1
        batch = batch.long()

        cnt = torch.bincount(batch, minlength=G).clamp_min(1).to(H.dtype)

        sum_g = torch.zeros(G, K, D, device=H.device, dtype=H.dtype)
        sum_g.index_add_(0, batch, H)
        mean_g = sum_g / cnt.view(G, 1, 1)

        Hc = H - mean_g[batch]

        sq_sum_g = torch.zeros(G, K, D, device=H.device, dtype=H.dtype)
        sq_sum_g.index_add_(0, batch, Hc * Hc)
        var_g = sq_sum_g / cnt.view(G, 1, 1)
        std_g = torch.sqrt(var_g + self.eps)

        Hn = Hc / std_g[batch]

        if self.affine:
            Hn = Hn * self.gamma + self.beta
        return Hn


class StructuralResponseBank(nn.Module):
    def __init__(
        self,
        K: int,
        degree: int,
        base_dim: int,
        token_dim: int,
        use_token_layer_norm: bool = True,
        use_token_l2_norm: bool = False,
        use_polynomial_filter_bank: bool = True,
    ):
        super().__init__()
        self.K = int(K)
        self.degree = int(degree)
        self.base_dim = int(base_dim)
        self.use_polynomial_filter_bank = bool(use_polynomial_filter_bank)

        self.coeff = (
            nn.Parameter(0.1 * torch.randn(self.K, self.degree + 1))
            if self.use_polynomial_filter_bank
            else None
        )
        self.proj = nn.Linear(self.base_dim, token_dim)

        self.ln = nn.LayerNorm(token_dim) if use_token_layer_norm else None
        self.use_token_l2 = bool(use_token_l2_norm)

    def forward(self, S: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        N = Z.size(0)
        if self.use_polynomial_filter_bank:
            outs = [apply_poly(S, Z, self.coeff[k]) for k in range(self.K)]
            H = torch.stack(outs, dim=1)
            H = self.proj(H.view(N * self.K, self.base_dim)).view(N, self.K, -1)
        else:
            H = self.proj(Z).view(N, 1, -1)
            if self.K > 1:
                H = H.expand(N, self.K, H.size(-1)).contiguous()

        if self.ln is not None:
            H = self.ln(H)
        if self.use_token_l2:
            H = H / (H.norm(dim=-1, keepdim=True) + 1e-8)
        return H


class ResGatedNodeMixer(nn.Module):
    def __init__(self, dim: int, num_layers: int, dropout: float, use_bn: bool = True):
        super().__init__()
        from torch_geometric.nn.conv.res_gated_graph_conv import ResGatedGraphConv
        self.convs = nn.ModuleList([ResGatedGraphConv(dim, dim) for _ in range(int(num_layers))])
        self.use_bn = bool(use_bn)
        self.bns = nn.ModuleList([nn.BatchNorm1d(dim) for _ in range(int(num_layers))]) if self.use_bn else None

        self.dropout = float(dropout)
        self.act = nn.GELU()
        self.ln = nn.LayerNorm(dim)

    def forward(self, H: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if H.dim() == 2:
            x = H
            s = x
            for li, conv in enumerate(self.convs):
                x = conv(x, edge_index)
                if self.bns is not None:
                    x = self.bns[li](x)
                x = self.act(x)
                if self.dropout > 0:
                    x = F.dropout(x, p=self.dropout, training=self.training)
                s = s + x
            return self.ln(x)

        N, K, D = H.shape
        outs = []
        for k in range(K):
            x = H[:, k, :]
            s = x
            for li, conv in enumerate(self.convs):
                x = conv(x, edge_index)
                if self.bns is not None:
                    x = self.bns[li](x)
                x = self.act(x)
                if self.dropout > 0:
                    x = F.dropout(x, p=self.dropout, training=self.training)
                s = s + x
            outs.append(self.ln(x))
        return torch.stack(outs, dim=1)


class SimpleGINLayer(nn.Module):
    def __init__(self, dim: int, use_bn: bool = True, num_filters: int = 1):
        super().__init__()
        self.dim = int(dim)
        self.num_filters = int(num_filters)
        self.use_bn = bool(use_bn)

        if self.num_filters == 1:
            self.lin = nn.Linear(2 * self.dim, self.dim)
            self.bn = nn.BatchNorm1d(self.dim) if self.use_bn else None
        else:
            w = torch.empty(self.num_filters, self.dim, 2 * self.dim)
            b = torch.empty(self.num_filters, self.dim)
            nn.init.kaiming_uniform_(w, a=5 ** 0.5)
            nn.init.uniform_(b, -0.01, 0.01)
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(b)
            self.bn = nn.ModuleList([nn.BatchNorm1d(self.dim) for _ in range(self.num_filters)]) if self.use_bn else None

        self.ln = nn.LayerNorm(self.dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            src, dst = edge_index[0], edge_index[1]
            agg = scatter_add_rows(x[src], dst, dim_size=x.size(0))
            h = torch.cat([x, agg], dim=-1)
            out = self.lin(h)
            if self.bn is not None:
                out = self.bn(out)
            return self.ln(x + out)

        N, K, D = x.shape
        assert K == self.num_filters and D == self.dim

        src, dst = edge_index[0], edge_index[1]
        agg = _scatter_add_rows_3d(x[src], dst, dim_size=N)
        h = torch.cat([x, agg], dim=-1)
        out = torch.einsum("nki,koi->nko", h, self.weight) + self.bias

        if self.bn is not None:
            outs = []
            for k in range(K):
                outs.append(self.bn[k](out[:, k, :]))
            out = torch.stack(outs, dim=1)

        return self.ln(x + out)


class SimpleGIN(nn.Module):
    def __init__(self, dim: int, num_layers: int, dropout: float, use_bn: bool, num_filters: int = 1):
        super().__init__()
        self.dim = int(dim)
        self.num_filters = int(num_filters)
        self.layers = nn.ModuleList(
            [SimpleGINLayer(self.dim, use_bn=use_bn, num_filters=self.num_filters) for _ in range(int(num_layers))]
        )
        self.dropout = float(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index)
            x = self.act(x)
            if self.dropout > 0:
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class TokenBlock(nn.Module):
    """
    Kept only for compatibility with your old config / imports.
    Not used in the new discussed model.
    """
    def __init__(self, token_dim: int, heads: int, attn_drop: float, ff_drop: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(token_dim, heads, dropout=attn_drop, batch_first=True)
        self.ln1 = nn.LayerNorm(token_dim)
        self.ff = nn.Sequential(
            nn.Linear(token_dim, 4 * token_dim),
            nn.GELU(),
            nn.Dropout(ff_drop),
            nn.Linear(4 * token_dim, token_dim),
            nn.Dropout(ff_drop),
        )
        self.ln2 = nn.LayerNorm(token_dim)

    def forward(self, x: torch.Tensor, node_chunk_size: int = 0) -> torch.Tensor:
        N = x.size(0)
        if node_chunk_size is None or int(node_chunk_size) <= 0 or int(node_chunk_size) >= N:
            a, _ = self.attn(x, x, x, need_weights=False)
            x = self.ln1(x + a)
            x = self.ln2(x + self.ff(x))
            return x

        out = torch.empty_like(x)
        cs = int(node_chunk_size)
        i = 0
        while i < N:
            j = min(N, i + cs)
            xi = x[i:j]
            ai, _ = self.attn(xi, xi, xi, need_weights=False)
            yi = self.ln1(xi + ai)
            yi = self.ln2(yi + self.ff(yi))
            out[i:j] = yi
            i = j
        return out


class GlobalStatsAnchorPerFilter(nn.Module):
    """
    per-graph, per-filter statistics anchor.

    For each graph/filter: mean, std, max.
    Then for each node/filter: [h, g, h-g, h*g] -> MLP -> context.
    Input/output: [N,K,D].
    """
    def __init__(
        self,
        dim: int,
        dropout: float = 0.0,
        eps: float = 1e-6,
        hidden_mult: int = 2,
        use_max: bool = True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.use_max = bool(use_max)

        stats_dim = 3 * self.dim if self.use_max else 2 * self.dim
        hidden = max(64, int(hidden_mult * self.dim))

        self.stats_proj = nn.Sequential(
            nn.Linear(stats_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, self.dim),
        )

        self.node_cond = nn.Sequential(
            nn.Linear(4 * self.dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, self.dim),
        )

        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.drop = nn.Dropout(float(dropout))
        self.ln = nn.LayerNorm(self.dim)

    def _compute_group_mean_std(self, H, batch, num_graphs):
        N, K, D = H.shape
        G = int(num_graphs)
        cnt = torch.bincount(batch, minlength=G).clamp_min(1).to(H.dtype)
        sum_g = torch.zeros(G, K, D, device=H.device, dtype=H.dtype)
        sum_g.index_add_(0, batch, H)
        mean_g = sum_g / cnt.view(G, 1, 1)
        Hc = H - mean_g[batch]
        sq_sum_g = torch.zeros(G, K, D, device=H.device, dtype=H.dtype)
        sq_sum_g.index_add_(0, batch, Hc * Hc)
        var_g = sq_sum_g / cnt.view(G, 1, 1)
        std_g = torch.sqrt(var_g + self.eps)
        return mean_g, std_g

    def _compute_group_max(self, H, batch, num_graphs):
        G = int(num_graphs)
        _, K, D = H.shape
        max_g = torch.full((G, K, D), -torch.inf, device=H.device, dtype=H.dtype)
        if hasattr(max_g, "index_reduce_"):
            max_g = max_g.index_reduce(0, batch, H, reduce="amax")
            return max_g
        for g in range(G):
            mask = (batch == g)
            if mask.any():
                max_g[g] = H[mask].amax(dim=0)
            else:
                max_g[g].zero_()
        return max_g

    def forward(
        self,
        H: torch.Tensor,
        batch: torch.Tensor,
        ptr: Optional[torch.Tensor] = None,
        graph_chunk_size: int = 64,
    ) -> torch.Tensor:
        del ptr, graph_chunk_size

        N, K, D = H.shape
        if N == 0:
            return H

        batch = batch.long()
        G = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        mean_g, std_g = self._compute_group_mean_std(H, batch, G)

        if self.use_max:
            max_g = self._compute_group_max(H, batch, G)
            stats = torch.cat([mean_g, std_g, max_g], dim=-1)
        else:
            stats = torch.cat([mean_g, std_g], dim=-1)

        g_anchor = self.stats_proj(stats)
        g_node = g_anchor[batch]

        feat = torch.cat([H, g_node, H - g_node, H * g_node], dim=-1)
        context = self.node_cond(feat)

        Y = self.drop(self.out_proj(context))
        return self.ln(Y)


class GatedFusion(nn.Module):
    """
    Kept for compatibility. Not used in the new model.
    """
    def __init__(self, D: int, K: int, out_dim: int, normalize_out: bool = False):
        super().__init__()
        self.D = int(D)
        self.K = int(K)
        self.normalize_out = bool(normalize_out)
        hidden_dim = 256
        self.out = nn.Sequential(
            nn.Linear(self.K * self.D, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, H: torch.Tensor, coeff: Optional[torch.Tensor] = None) -> torch.Tensor:
        N, K, D = H.shape
        E = self.out(H.reshape(N, K * D))
        return F.normalize(E, p=2, dim=-1) if self.normalize_out else E


class ComparativeXFMixer(nn.Module):
    """
    Pairwise comparative cross-frequency mixer.
    Input: [N, K, D]

    Returns raw mixing signal only — no internal residual or LayerNorm.
    FiLMFromInfos applies F.layer_norm to I_xf before consuming it.
    Output: [N, K, D]
    """
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        self.dropout = float(dropout)

        self.phi = nn.Sequential(
            nn.Linear(4 * self.dim, self.dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.dim, self.dim),
        )

        self.psi = nn.Sequential(
            nn.Linear(2 * self.dim, self.dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.dim, self.dim),
        )

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        N, K, D = H.shape

        hk = H.unsqueeze(2).expand(N, K, K, D)
        hj = H.unsqueeze(1).expand(N, K, K, D)

        diff = hk - hj
        prod = hk * hj

        pair_feat = torch.cat([hk, hj, diff, prod], dim=-1)  # [N,K,K,4D]
        pair_msg = self.phi(pair_feat)                        # [N,K,K,D]

        mask = (~torch.eye(K, dtype=torch.bool, device=H.device)).view(1, K, K, 1)
        pair_msg = pair_msg * mask

        agg = pair_msg.sum(dim=2)                            # [N,K,D]

        return self.psi(torch.cat([H, agg], dim=-1))


class FiLMFromInfos(nn.Module):
    """
    Build FiLM params from concatenated XF/local/global infos.
    Output gamma, beta both [N,K,D].

    Kept per-block: this is the only per-block module. Even though
    xf/local/glb are shared, each block's FiLM learns which direction
    to steer H at that specific depth — breaking depth symmetry at
    minimal parameter cost (3D -> 2D MLP per block only).
    """
    def __init__(self, dim: int, hidden_mult: int = 1, dropout: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        hidden = int(max(32, hidden_mult * dim))
        self.net = nn.Sequential(
            nn.Linear(3 * self.dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, 2 * self.dim),
        )

    def forward(self, I_xf: torch.Tensor, I_loc: torch.Tensor, I_glb: torch.Tensor):
        U = torch.cat(
            [
                F.layer_norm(I_xf, I_xf.shape[-1:]),
                F.layer_norm(I_loc, I_loc.shape[-1:]),
                F.layer_norm(I_glb, I_glb.shape[-1:]),
            ],
            dim=-1,
        )
        gb = self.net(U)
        gamma_raw, beta = torch.chunk(gb, 2, dim=-1)
        gamma = 1.0 + torch.tanh(gamma_raw)
        return gamma, beta


class BandConcatProject(nn.Module):
    def __init__(self, D: int, K: int, out_dim: int, normalize_out: bool = False):
        super().__init__()
        self.D = int(D)
        self.K = int(K)
        self.normalize_out = bool(normalize_out)
        hidden_dim = max(256, self.D)
        self.out = nn.Sequential(
            nn.Linear(self.K * self.D, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        N, K, D = H.shape
        E = self.out(H.reshape(N, K * D))
        return E


@dataclass
class CondPSEEncoderConfig:
    probe_dim: int = 256
    num_probes: int = 1
    token_dim: int = 256
    pooled_dim: int = 256

    num_filters: int = 4
    poly_degree: int = 15
    num_blocks: int = 6

    # old fields kept for compatibility
    attn_heads: int = 8
    attn_dropout: float = 0.0
    ff_dropout: float = 0.0

    node_mixer_layers: int = 2
    node_mixer_dropout: float = 0.0
    node_mixer_use_bn: bool = False
    node_mixer_shared: bool = True

    use_token_layer_norm: bool = True
    use_token_l2_norm: bool = False

    global_linear_attn_dropout: float = 0.0
    global_linear_attn_qk_dim: int = 128
    global_linear_attn_eps: float = 1e-6

    node_chunk_size: int = 0
    graph_chunk_size: int = 64
    use_token_attn: bool = True

    node_mixer_type: str = "resgated"  # "gin" or "resgated"

    # new optional fields
    use_polynomial_filter_bank: bool = True
    use_cross_filter_conditioning: bool = True
    use_local_conditioning: bool = True
    use_global_conditioning: bool = True
    film_hidden_mult: int = 1
    film_dropout: float = 0.0
    residual_scale_init: float = 1.0
    normalize_out: bool = False


class CondPSEEncoder(nn.Module):
    """
    Shared-body, per-block-FiLM encoder.

    Sharing strategy
    ----------------
    xf   (ComparativeXFMixer)        SHARED — cross-filter relationships are
                                     graph-structural, not depth-specific.

    local (ResGatedNodeMixer)        SHARED — message passing operator is the
                                     same at every depth; H evolves so the
                                     shared module sees different inputs each
                                     block even with identical weights.

    glb  (GlobalStatsAnchorPerFilter) SHARED — stats are recomputed from the
                                     current H each block, so the module
                                     naturally sees depth-varying inputs.

    film (FiLMFromInfos)             PER-BLOCK — the only per-block module.
                                     Each depth learns its own steering
                                     direction (which filters/dims to amplify)
                                     given the shared signal extractions.
                                     This breaks depth symmetry at minimal
                                     parameter cost: one small MLP per block.

    res_scales                       PER-BLOCK — one scalar per iteration,
                                     controls update magnitude per depth.
                                     Negligible parameter count.
    """
    def __init__(self, cfg: CondPSEEncoderConfig):
        super().__init__()
        self.cfg = cfg
        base_dim = cfg.probe_dim * cfg.num_probes

        self.bank = StructuralResponseBank(
            K=cfg.num_filters,
            degree=cfg.poly_degree,
            base_dim=base_dim,
            token_dim=cfg.token_dim,
            use_token_layer_norm=cfg.use_token_layer_norm,
            use_token_l2_norm=cfg.use_token_l2_norm,
            use_polynomial_filter_bank=cfg.use_polynomial_filter_bank,
        )

        # ── shared modules ──────────────────────────────────────────────────
        self.xf = ComparativeXFMixer(dim=cfg.token_dim, dropout=cfg.ff_dropout)

        if cfg.node_mixer_shared:
            self.local = ResGatedNodeMixer(
                cfg.token_dim, cfg.node_mixer_layers, cfg.node_mixer_dropout, use_bn=cfg.node_mixer_use_bn
            )
        else:
            self.local = nn.ModuleList(
                [
                    ResGatedNodeMixer(
                        cfg.token_dim, cfg.node_mixer_layers, cfg.node_mixer_dropout, use_bn=cfg.node_mixer_use_bn
                    )
                    for _ in range(cfg.num_filters)
                ]
            )

        self.glb = GlobalStatsAnchorPerFilter(
            dim=cfg.token_dim,
            dropout=float(cfg.global_linear_attn_dropout),
            eps=float(cfg.global_linear_attn_eps),
            hidden_mult=2,
            use_max=True,
        )

        # ── per-block modules ───────────────────────────────────────────────
        self.film_blocks = nn.ModuleList([
            FiLMFromInfos(
                dim=cfg.token_dim,
                hidden_mult=cfg.film_hidden_mult,
                dropout=cfg.film_dropout,
            )
            for _ in range(cfg.num_blocks)
        ])

        # per-block residual scale — num_blocks scalars, negligible capacity
        self.res_scales = nn.Parameter(torch.tensor(float(cfg.residual_scale_init)))

        # ── normalisation ───────────────────────────────────────────────────
        self.state_ln = nn.LayerNorm(cfg.token_dim)
        self.state_ln2 = nn.LayerNorm(cfg.token_dim)
        self.block_ln = nn.LayerNorm(cfg.token_dim)
        self.final_ln = nn.LayerNorm(cfg.token_dim)

        self.fuser = BandConcatProject(
            D=cfg.token_dim,
            K=cfg.num_filters,
            out_dim=cfg.pooled_dim,
            normalize_out=cfg.normalize_out,
        )

        self.graph_norm = GraphNormKF(
            K=cfg.num_filters,
            D=cfg.token_dim,
            eps=1e-5,
            affine=True,
            per_filter=True,
        )

    def _run_local(self, H: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        local = self.local
        if isinstance(local, nn.ModuleList):
            return torch.stack([local[k](H[:, k, :], edge_index) for k in range(H.size(1))], dim=1)
        if isinstance(local, ResGatedNodeMixer):
            return local(H, edge_index)
        if isinstance(local, SimpleGIN) and H.dim() == 3 and local.num_filters == H.size(1):
            return local(H, edge_index)
        return torch.stack([local(H[:, k, :], edge_index) for k in range(H.size(1))], dim=1)

    def encode(self, S: torch.Tensor, Z: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        S = S.float() if S.dtype != torch.float32 else S
        Z = Z.float() if Z.dtype != torch.float32 else Z

        H = self.bank(S, Z)       # [N,K,D]
        H = self.state_ln(H)

        edge_index = edge_index_from_sparse(S)

        for i, film in enumerate(self.film_blocks):
            Hn = self.state_ln2(H)

            # shared signal extraction — same weights every block,
            # different inputs because H has evolved
            I_xf = self.xf(Hn) if self.cfg.use_cross_filter_conditioning else torch.zeros_like(Hn)
            I_loc = self._run_local(Hn, edge_index) if self.cfg.use_local_conditioning else torch.zeros_like(Hn)
            I_glb = (
                self.glb(Hn, batch=batch, graph_chunk_size=int(self.cfg.graph_chunk_size))
                if self.cfg.use_global_conditioning
                else torch.zeros_like(Hn)
            )

            # per-block steering — each FiLM learns which direction to push
            # H at this specific depth given the shared signal extractions
            gamma, beta = film(I_xf, I_loc, I_glb)

            H_update = gamma * H + beta
            H = H + self.res_scales * H_update
            H = self.block_ln(H)

        H = self.final_ln(H)
        return self.fuser(H)

    def forward(self, S: torch.Tensor, Z: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        return self.encode(S, Z, batch)

    @torch.no_grad()
    def get_post_block_representations(
        self,
        S: torch.Tensor,
        Z: torch.Tensor,
        batch: torch.Tensor,
        return_bank: bool = True,
        return_final_tokens: bool = True,
        return_fused: bool = True,
        detach: bool = True,
    ):
        """
        Run the encoder and return intermediate post-block representations.

        Returns a dict with:
            - "bank":         [N, K, D]          (optional)
            - "blocks":       list of [N, K, D], one per block
            - "final_tokens": [N, K, D]          (optional)
            - "fused":        [N, pooled_dim]    (optional)
        """
        S = S.float() if S.dtype != torch.float32 else S
        Z = Z.float() if Z.dtype != torch.float32 else Z

        def maybe_detach(x):
            return x.detach().cpu() if detach else x

        out = {"blocks": []}

        H = self.bank(S, Z)
        H = self.state_ln(H)

        if return_bank:
            out["bank"] = maybe_detach(H)

        edge_index = edge_index_from_sparse(S)

        for i, film in enumerate(self.film_blocks):
            Hn = self.state_ln(H)

            I_xf = self.xf(Hn) if self.cfg.use_cross_filter_conditioning else torch.zeros_like(Hn)
            I_loc = self._run_local(Hn, edge_index) if self.cfg.use_local_conditioning else torch.zeros_like(Hn)
            I_glb = (
                self.glb(Hn, batch=batch, graph_chunk_size=int(self.cfg.graph_chunk_size))
                if self.cfg.use_global_conditioning
                else torch.zeros_like(Hn)
            )

            gamma, beta = film(I_xf, I_loc, I_glb)

            H_update = gamma * H + beta
            H = H + self.res_scales * H_update
            H = self.block_ln(H)

            out["blocks"].append(maybe_detach(H))

        H = self.final_ln(H)

        if return_final_tokens:
            out["final_tokens"] = maybe_detach(H)

        if return_fused:
            E = self.fuser(H)
            out["fused"] = maybe_detach(E)

        return out
