import torch
import torch.nn as nn
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.models.layer import new_layer_config, MLP
from torch_geometric.graphgym.register import register_head, pooling_dict


def _pad_and_stack(x1: torch.Tensor, x2: torch.Tensor, pad1: int, pad2: int):
    padded_x1 = nn.functional.pad(x1, (0, pad2))
    padded_x2 = nn.functional.pad(x2, (pad1, 0))
    return torch.vstack([padded_x1, padded_x2])


def _apply_index(batch, virtual_node: bool, pad_node: int, pad_graph: int):
    graph_pred, graph_true = batch.graph_feature, batch.y_graph
    node_pred, node_true = batch.node_feature, batch.y
    if virtual_node:
        # Remove virtual node
        idx = torch.concat([
            torch.where(batch.batch == i)[0][:-1]
            for i in range(batch.batch.max().item() + 1)
        ])
        node_pred, node_true = node_pred[idx], node_true[idx]

    # Stack node predictions on top of graph predictions and pad with zeros
    pred = _pad_and_stack(node_pred, graph_pred, pad_node, pad_graph)
    true = _pad_and_stack(node_true, graph_true, pad_node, pad_graph)

    return pred, true


def _graph_emb_from_batch(batch, pooling):
    if hasattr(batch, "condpse_graph_emb"):
        return batch.condpse_graph_emb
    return pooling(batch.x, batch.batch)


@register_head('inductive_hybrid')
class GNNInductiveHybridHead(nn.Module):
    """
    GNN prediction head for inductive node and graph prediction tasks.

    Args:
        dim_in (int): Input dimension
        dim_out (int): Output dimension. Not used. Use share.num_node_targets
            and share.num_graph_targets instead.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.node_target_dim = cfg.share.num_node_targets
        self.graph_target_dim = cfg.share.num_graph_targets
        self.virtual_node = cfg.virtual_node
        num_layers = cfg.gnn.layers_post_mp

        self.node_post_mp = MLP(
            new_layer_config(dim_in, self.node_target_dim, num_layers,
                             has_act=False, has_bias=True, cfg=cfg))

        self.graph_pooling = pooling_dict[cfg.model.graph_pooling]
        self.graph_post_mp = MLP(
            new_layer_config(dim_in, self.graph_target_dim, num_layers,
                             has_act=False, has_bias=True, cfg=cfg))

    def forward(self, batch):
        batch.node_feature = self.node_post_mp(batch.x)
        graph_emb = _graph_emb_from_batch(batch, self.graph_pooling)
        batch.graph_feature = self.graph_post_mp(graph_emb)
        return _apply_index(batch, self.virtual_node, self.node_target_dim,
                            self.graph_target_dim)


@register_head('inductive_hybrid_multi')
class GNNInductiveHybridMultiHead(nn.Module):
    """
    GNN prediction head for inductive node and graph prediction tasks using
    individual MLP for each task.

    Args:
        dim_in (int): Input dimension
        dim_out (int): Output dimension. Not used. Use share.num_node_targets
            and share.num_graph_targets instead.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.node_target_dim = cfg.share.num_node_targets
        self.graph_target_dim = cfg.share.num_graph_targets
        self.virtual_node = cfg.virtual_node
        num_layers = cfg.gnn.layers_post_mp

        layer_config = new_layer_config(dim_in, 1, num_layers,
                                        has_act=False, has_bias=True, cfg=cfg)
        if cfg.gnn.multi_head_dim_inner is not None:
            layer_config.dim_inner = cfg.gnn.multi_head_dim_inner
        self.node_post_mps = nn.ModuleList([MLP(layer_config) for _ in
                                            range(self.node_target_dim)])

        self.graph_pooling = pooling_dict[cfg.model.graph_pooling]
        self.graph_post_mp = MLP(
            new_layer_config(dim_in, self.graph_target_dim, num_layers,
                             has_act=False, has_bias=True, cfg=cfg))

    def forward(self, batch):
        batch.node_feature = torch.hstack([m(batch.x)
                                           for m in self.node_post_mps])
        graph_emb = _graph_emb_from_batch(batch, self.graph_pooling)
        batch.graph_feature = self.graph_post_mp(graph_emb)
        return _apply_index(batch, self.virtual_node, self.node_target_dim,
                            self.graph_target_dim)


@register_head('inductive_hybrid_multi_aux_nodegraph')
class GNNInductiveHybridMultiAuxNodeGraphHead(nn.Module):
    """
    Main hybrid pretraining head plus an auxiliary graph prediction head that
    must read from the exported node embeddings. The auxiliary head is consumed
    by custom_train and is intentionally not included in logger metrics.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.node_target_dim = cfg.share.num_node_targets
        self.graph_target_dim = cfg.share.num_graph_targets
        self.virtual_node = cfg.virtual_node
        num_layers = cfg.gnn.layers_post_mp

        layer_config = new_layer_config(dim_in, 1, num_layers,
                                        has_act=False, has_bias=True, cfg=cfg)
        if cfg.gnn.multi_head_dim_inner is not None:
            layer_config.dim_inner = cfg.gnn.multi_head_dim_inner
        self.node_post_mps = nn.ModuleList([MLP(layer_config) for _ in
                                            range(self.node_target_dim)])

        self.graph_pooling = pooling_dict[cfg.model.graph_pooling]
        self.graph_post_mp = MLP(
            new_layer_config(dim_in, self.graph_target_dim, num_layers,
                             has_act=False, has_bias=True, cfg=cfg))
        self.aux_graph_post_mp = MLP(
            new_layer_config(dim_in, self.graph_target_dim, num_layers,
                             has_act=False, has_bias=True, cfg=cfg))

    def forward(self, batch):
        batch.node_feature = torch.hstack([m(batch.x)
                                           for m in self.node_post_mps])
        main_graph_emb = _graph_emb_from_batch(batch, self.graph_pooling)
        batch.graph_feature = self.graph_post_mp(main_graph_emb)

        node_graph_emb = self.graph_pooling(batch.x, batch.batch)
        batch.condpse_aux_graph_feature = self.aux_graph_post_mp(node_graph_emb)
        batch.condpse_aux_graph_true = batch.y_graph
        return _apply_index(batch, self.virtual_node, self.node_target_dim,
                            self.graph_target_dim)


@register_head('inductive_hybrid_multi_both')
class GNNInductiveHybridMultiBothHead(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.node_target_dim = cfg.share.num_node_targets
        self.graph_target_dim = cfg.share.num_graph_targets
        self.virtual_node = cfg.virtual_node
        num_layers = cfg.gnn.layers_post_mp

        node_lc = new_layer_config(dim_in, 1, num_layers, has_act=False, has_bias=True, cfg=cfg)
        if cfg.gnn.multi_head_dim_inner is not None:
            node_lc.dim_inner = cfg.gnn.multi_head_dim_inner
        self.node_post_mps = nn.ModuleList([MLP(node_lc) for _ in range(self.node_target_dim)])

        self.graph_pooling = pooling_dict[cfg.model.graph_pooling]


        graph_lc = new_layer_config(dim_in, 1, num_layers, has_act=False, has_bias=True, cfg=cfg)
        if cfg.gnn.multi_head_dim_inner is not None:
            graph_lc.dim_inner = cfg.gnn.multi_head_dim_inner
        self.graph_post_mps = nn.ModuleList([MLP(graph_lc) for _ in range(self.graph_target_dim)])

    def forward(self, batch):
        batch.node_feature = torch.hstack([m(batch.x) for m in self.node_post_mps])
        graph_emb = _graph_emb_from_batch(batch, self.graph_pooling)
        batch.graph_feature = torch.hstack([m(graph_emb) for m in self.graph_post_mps])
        return _apply_index(batch, self.virtual_node, self.node_target_dim, self.graph_target_dim)


@register_head('inductive_hybrid_multi_typed_graph')
class GNNInductiveHybridMultiTypedGraphHead(nn.Module):
    """
    Node-wise multi-head prediction plus separate graph heads for EigVals and
    CycleGE. The graph target layout from the current configs is
    EigVals(4) + CycleGE(7).
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.node_target_dim = cfg.share.num_node_targets
        self.graph_target_dim = cfg.share.num_graph_targets
        self.virtual_node = cfg.virtual_node
        self.eig_target_dim = min(4, self.graph_target_dim)
        self.cycle_target_dim = self.graph_target_dim - self.eig_target_dim
        num_layers = cfg.gnn.layers_post_mp

        node_lc = new_layer_config(dim_in, 1, num_layers, has_act=False, has_bias=True, cfg=cfg)
        if cfg.gnn.multi_head_dim_inner is not None:
            node_lc.dim_inner = cfg.gnn.multi_head_dim_inner
        self.node_post_mps = nn.ModuleList([MLP(node_lc) for _ in range(self.node_target_dim)])

        self.graph_pooling = pooling_dict[cfg.model.graph_pooling]
        self.eig_post_mp = MLP(
            new_layer_config(dim_in, self.eig_target_dim, num_layers,
                             has_act=False, has_bias=True, cfg=cfg))
        self.cycle_post_mp = None
        if self.cycle_target_dim > 0:
            self.cycle_post_mp = MLP(
                new_layer_config(dim_in, self.cycle_target_dim, num_layers,
                                 has_act=False, has_bias=True, cfg=cfg))

    def forward(self, batch):
        batch.node_feature = torch.hstack([m(batch.x) for m in self.node_post_mps])
        graph_emb = _graph_emb_from_batch(batch, self.graph_pooling)
        graph_parts = [self.eig_post_mp(graph_emb)]
        if self.cycle_post_mp is not None:
            graph_parts.append(self.cycle_post_mp(graph_emb))
        batch.graph_feature = torch.hstack(graph_parts)
        return _apply_index(batch, self.virtual_node, self.node_target_dim, self.graph_target_dim)


@register_head('inductive_graph_only')
class GNNInductiveGraphOnlyHead(nn.Module):
    """
    Graph-target-only pretraining head for diagnosing whether an encoder can
    learn y_graph without node PE targets dominating the objective.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.graph_target_dim = cfg.share.num_graph_targets
        num_layers = cfg.gnn.layers_post_mp

        self.graph_pooling = pooling_dict[cfg.model.graph_pooling]
        self.graph_post_mp = MLP(
            new_layer_config(dim_in, self.graph_target_dim, num_layers,
                             has_act=False, has_bias=True, cfg=cfg))

    def forward(self, batch):
        graph_emb = _graph_emb_from_batch(batch, self.graph_pooling)
        batch.graph_feature = self.graph_post_mp(graph_emb)
        return batch.graph_feature, batch.y_graph
