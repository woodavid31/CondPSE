from torch_geometric.graphgym.register import register_config
from yacs.config import CfgNode as CN


@register_config("condpse_cfg")
def condpse_cfg(cfg):
    """
    Default config for CondPSE.
    IMPORTANT: YACS does NOT allow dict assignments; use CfgNode (CN).
    """
    if not hasattr(cfg, "condpse"):
        cfg.condpse = CN()

    # Z dimension comes from NormalSE => dim_in must match probe_dim*num_probes
    cfg.condpse.probe_dim = 256
    cfg.condpse.num_probes = 1

    cfg.condpse.token_dim = 256
    cfg.condpse.pooled_dim = 256

    cfg.condpse.num_filters = 4
    cfg.condpse.poly_degree = 15
    cfg.condpse.num_blocks = 6

    cfg.condpse.attn_heads = 8
    cfg.condpse.attn_dropout = 0.0
    cfg.condpse.ff_dropout = 0.0

    cfg.condpse.node_mixer_layers = 2
    cfg.condpse.node_mixer_dropout = 0.0
    cfg.condpse.node_mixer_use_bn = False
    cfg.condpse.node_mixer_shared = True

    cfg.condpse.use_token_layer_norm = True
    cfg.condpse.use_token_l2_norm = False
    cfg.condpse.use_polynomial_filter_bank = True
    cfg.condpse.use_cross_filter_conditioning = True
    cfg.condpse.use_local_conditioning = True
    cfg.condpse.use_global_conditioning = True

    cfg.condpse.global_linear_attn_dropout = 0.0
    cfg.condpse.global_linear_attn_qk_dim = 128
    cfg.condpse.global_linear_attn_eps = 1e-6

    cfg.condpse.add_self_loops = False
    cfg.condpse.adj_norm = "none"  # none|rw|sym
