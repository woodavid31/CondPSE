import torch
import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_network

from graphgym.network.condpse_encoder import (
    CondPSEEncoder,
    CondPSEEncoderConfig,
)


def _build_sparse_adj(edge_index, num_nodes, add_self_loops, adj_norm, device):
    ei = edge_index
    if add_self_loops:
        loop = torch.arange(num_nodes, device=device)
        loop = torch.stack([loop, loop], dim=0)
        ei = torch.cat([ei, loop], dim=1)

    val = torch.ones(ei.size(1), device=device, dtype=torch.float32)
    s = torch.sparse_coo_tensor(ei, val, size=(num_nodes, num_nodes), device=device).coalesce()

    adj_norm = str(adj_norm).lower()
    if adj_norm == "none":
        return s

    row, col = s.indices()
    v = s.values()

    deg = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    deg.index_add_(0, row, v)

    if adj_norm == "rw":
        inv = deg.clamp_min(1.0).reciprocal()
        v = v * inv[row]
        return torch.sparse_coo_tensor(s.indices(), v, s.size(), device=device).coalesce()

    if adj_norm == "sym":
        inv_sqrt = deg.clamp_min(1.0).pow(-0.5)
        v = v * inv_sqrt[row] * inv_sqrt[col]
        return torch.sparse_coo_tensor(s.indices(), v, s.size(), device=device).coalesce()

    raise ValueError(f"Unknown adj_norm={adj_norm!r} (use none|rw|sym)")


@register_network("CondPSEPretrain")
class CondPSEPretrainNet(torch.nn.Module):
    """
    CondPSE pretraining backbone that matches the released checkpoint format.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        cp = cfg.condpse

        base_dim = int(cp.probe_dim) * int(cp.num_probes)
        if int(cfg.dim_in) != base_dim:
            raise ValueError(
                f"cfg.dim_in={cfg.dim_in} but condpse.probe_dim*num_probes={base_dim}. "
                f"Fix YAML so they match."
            )

        enc_cfg = CondPSEEncoderConfig(
            probe_dim=int(cp.probe_dim),
            num_probes=int(cp.num_probes),
            token_dim=int(cp.token_dim),
            pooled_dim=int(cp.pooled_dim),
            num_filters=int(cp.num_filters),
            poly_degree=int(cp.poly_degree),
            num_blocks=int(cp.num_blocks),
            attn_heads=int(cp.attn_heads),
            attn_dropout=float(cp.attn_dropout),
            ff_dropout=float(cp.ff_dropout),
            node_mixer_layers=int(cp.node_mixer_layers),
            node_mixer_dropout=float(cp.node_mixer_dropout),
            node_mixer_use_bn=bool(cp.node_mixer_use_bn),
            node_mixer_shared=bool(cp.node_mixer_shared),
            use_token_layer_norm=bool(cp.use_token_layer_norm),
            use_token_l2_norm=bool(cp.use_token_l2_norm),
            use_polynomial_filter_bank=bool(cp.use_polynomial_filter_bank),
            use_cross_filter_conditioning=bool(cp.use_cross_filter_conditioning),
            use_local_conditioning=bool(cp.use_local_conditioning),
            use_global_conditioning=bool(cp.use_global_conditioning),
            global_linear_attn_dropout=float(cp.global_linear_attn_dropout),
            global_linear_attn_qk_dim=int(cp.global_linear_attn_qk_dim),
            global_linear_attn_eps=float(cp.global_linear_attn_eps),
            node_chunk_size=int(getattr(cp, "node_chunk_size", 0)),
            graph_chunk_size=int(getattr(cp, "graph_chunk_size", 64)),
            use_token_attn=bool(getattr(cp, "use_token_attn", True)),
            node_mixer_type=str(getattr(cp, "node_mixer_type", "resgated")),
            film_hidden_mult=int(getattr(cp, "film_hidden_mult", 1)),
            film_dropout=float(getattr(cp, "film_dropout", 0.0)),
            residual_scale_init=float(getattr(cp, "residual_scale_init", 1.0)),
            normalize_out=bool(getattr(cp, "normalize_out", False)),
        )
        self.encoder = CondPSEEncoder(enc_cfg)

        GNNHead = register.head_dict[cfg.gnn.head]
        self.post_mp = GNNHead(dim_in=int(cp.pooled_dim), dim_out=dim_out)

        self.add_self_loops = bool(cp.add_self_loops)
        self.adj_norm = str(cp.adj_norm)

    def forward(self, batch):
        device = batch.edge_index.device
        num_nodes = int(batch.num_nodes)

        z = batch.x
        if z is None:
            raise ValueError("batch.x is None. Ensure dataset.input_node_encoders includes NormalSE.")
        if z.dim() != 2:
            raise ValueError(f"Expected batch.x [N, dim], got {tuple(z.shape)}")

        s = _build_sparse_adj(
            edge_index=batch.edge_index,
            num_nodes=num_nodes,
            add_self_loops=self.add_self_loops,
            adj_norm=self.adj_norm,
            device=device,
        )

        batch.x = self.encoder.encode(s, z, batch=batch.batch)
        return self.post_mp(batch)
