import torch.nn.functional as F
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_loss
from torch_geometric.utils import to_dense_batch
import torch


def _dense_by_graph(pred, true, bidx):
    bidx = bidx + 1 if bidx.min() == -1 else bidx
    pred_dense = to_dense_batch(pred, bidx)[0]  # [G, T]
    true_dense = to_dense_batch(true, bidx)[0]  # [G, T]
    return pred_dense, true_dense





def cosim_col_sep(pred, true, bidx):
    bidx = bidx + 1 if bidx.min() == -1 else bidx
    pred_dense = to_dense_batch(pred, bidx)[0]
    true_dense = to_dense_batch(true, bidx)[0]
    mask = (true_dense == 0).all(1)  # exclude trivial features from loss
    loss = 1 - F.cosine_similarity(pred_dense, true_dense, dim=1)[~mask].mean()
    return loss


@register_loss("cosine_similarity_loss")
def cosim_losses(pred, true, batch_idx=None):
    if cfg.model.loss_fun in ["cosim_col", "cosim_row"]:
        dim = 1 if cfg.model.loss_fun.endswith("row") else 0
        loss = 1 - F.cosine_similarity(pred, true, dim=dim).mean()
        return loss, pred
    if cfg.model.loss_fun == "cosim_col_sep":  # separate by graph instances
        loss = cosim_col_sep(pred, true, batch_idx)
        return loss, pred


@register_loss("mae_cosine_similarity_loss")
def mae_cosim_losses(pred, true, batch_idx=None):
    if cfg.model.loss_fun == "mae_cosim_col":
        mae_loss = F.l1_loss(pred, true)
        cosim_loss = 1 - F.cosine_similarity(pred, true, dim=0).mean()
        loss = mae_loss + cosim_loss
        return loss, pred
    if cfg.model.loss_fun == "mae_cosim_col_sep":
        if batch_idx is None:
            raise ValueError("mae_cosim_col_sep requires batch index as "
                             "input to distinguish different graphs.")
        mae_loss = F.l1_loss(pred, true)
        cosim_loss = cosim_col_sep(pred, true, batch_idx)
        loss = mae_loss + cosim_loss
        return loss, pred

    if cfg.model.loss_fun == "mae_cosim_col_sep_graph_std":
        if batch_idx is None:
            raise ValueError("mae_cosim_col_sep_graph_std requires batch index.")

        graph_rows = batch_idx == -1
        node_rows = ~graph_rows
        losses = []

        if node_rows.any():
            losses.append(F.l1_loss(pred[node_rows], true[node_rows]))

        if graph_rows.any():
            graph_pred = pred[graph_rows]
            graph_true = true[graph_rows]
            active_cols = graph_true.abs().sum(dim=0) > 0
            graph_pred = graph_pred[:, active_cols]
            graph_true = graph_true[:, active_cols]
            mean = graph_true.mean(dim=0, keepdim=True)
            std = graph_true.std(dim=0, keepdim=True).clamp_min(1e-6)
            losses.append(F.l1_loss((graph_pred - mean) / std, (graph_true - mean) / std))

        mae_loss = sum(losses) / max(len(losses), 1)
        cosim_loss = cosim_col_sep(pred, true, batch_idx)
        loss = mae_loss + cosim_loss
        return loss, pred
