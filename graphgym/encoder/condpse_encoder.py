import torch
import torch.nn as nn
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_node_encoder


@register_node_encoder("CondPSE")
class CondPSENodeEncoder(nn.Module):
    def __init__(self, dim_emb, expand_x=True):
        super().__init__()
        pecfg = cfg.posenc_CondPSE
        norm_type = str(pecfg.raw_norm_type).lower()
        dim_pe = int(pecfg.dim_pe)

        # This must be set during precompute
        condpse_dim_out = int(cfg.share.pt_dim_out_condpse)

        if expand_x:
            dim_in = int(cfg.share.dim_in)
            self.linear_x = nn.Linear(dim_in, dim_emb - dim_pe)
        self.expand_x = expand_x

        self.raw_norm = None
        if norm_type == "batchnorm":
            self.raw_norm = nn.BatchNorm1d(condpse_dim_out)

        self.dropout_be = nn.Dropout(p=float(pecfg.input_dropout_be))
        self.dropout_ae = nn.Dropout(p=float(pecfg.input_dropout_ae))

        model_type = str(pecfg.model).lower()
        n_layers = int(pecfg.layers)
        activation = nn.ReLU

        if model_type == "mlp":
            layers = []
            if n_layers == 1:
                layers += [nn.Linear(condpse_dim_out, dim_pe), activation()]
            else:
                layers += [nn.Linear(condpse_dim_out, 2 * dim_pe), activation()]
                for _ in range(n_layers - 2):
                    layers += [nn.Linear(2 * dim_pe, 2 * dim_pe), activation()]
                layers += [nn.Linear(2 * dim_pe, dim_pe), activation()]
            self.pe_encoder = nn.Sequential(*layers)
        elif model_type == "linear":
            self.pe_encoder = nn.Linear(condpse_dim_out, dim_pe)
        else:
            raise ValueError(f"CondPSE encoder model {model_type!r} not supported")

    def forward(self, batch):
        if not hasattr(batch, "pestat_CondPSE"):
            raise ValueError("Need precomputed batch.pestat_CondPSE (enable posenc_CondPSE).")

        pos_enc = batch.pestat_CondPSE
        pos_enc = torch.nan_to_num(pos_enc, nan=0.0, posinf=1e4, neginf=-1e4)
        pos_enc = pos_enc.clamp(min=-1e4, max=1e4)
        pos_enc = self.dropout_be(pos_enc)
        pos_enc = self.raw_norm(pos_enc) if self.raw_norm else pos_enc
        pos_enc = self.pe_encoder(pos_enc)
        pos_enc = torch.nan_to_num(pos_enc, nan=0.0, posinf=1e4, neginf=-1e4)
        pos_enc = pos_enc.clamp(min=-1e4, max=1e4)
        pos_enc = self.dropout_ae(pos_enc)

        h = self.linear_x(batch.x) if self.expand_x else batch.x
        batch.x = torch.cat((h, pos_enc), dim=1)
        return batch
