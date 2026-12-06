"""
Deep-learning architectures. One configurable network, `CartelNet`, with three branches:

  tab    MLP over the firm's tabular screen vector                         (FirmMLP)
  seq    Transformer encoder over the firm's last L bids, attention-pooled  (BidSeq-Transformer)
  graph  relational GCN over the firm graph: two co-bidding and three identity relations, each with
         its own weight matrix, residual + LayerNorm                             (Firm-GNN)

The model zoo is a choice of branches:
  mlp      = tab                 seq = seq only            gnn = tab -> graph
  cartelnet = tab + graph + seq  (fused late, end-to-end)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHS = {"mlp": ("tab",), "seq": ("seq",), "gnn": ("tab", "graph"), "cartelnet": ("tab", "graph", "seq"),
         "tabseq": ("tab", "seq")}   # tabseq = CartelNet without the graph branch (ablation)


class TabEncoder(nn.Module):
    def __init__(self, d_in: int, h: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class SeqEncoder(nn.Module):
    """Bid tokens = Linear(numeric) + Emb(procedure) + Emb(CPV division) + Emb(buyer region) + Emb(recency).
    Pre-LN Transformer encoder, then attention pooling (weights are returned for explanation)."""

    def __init__(self, d_tok: int, n_cpv: int, n_reg: int, max_len: int, d: int, heads: int, layers: int,
                 dropout: float):
        super().__init__()
        self.num = nn.Linear(d_tok, d)
        self.e_method = nn.Embedding(6, d, padding_idx=0)
        self.e_cpv = nn.Embedding(n_cpv + 2, d, padding_idx=0)
        self.e_reg = nn.Embedding(n_reg + 2, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.len_proj = nn.Linear(1, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, c, lengths, return_attn: bool = False):
        B, L, _ = x.shape
        pos = torch.arange(L, device=x.device)
        mask = pos[None, :] >= lengths[:, None]                      # True = padding
        h = self.num(x) + self.e_method(c[..., 0]) + self.e_cpv(c[..., 1]) + self.e_reg(c[..., 2]) + self.pos(pos)
        h = self.enc(self.drop(h), src_key_padding_mask=mask)
        h = self.norm(h)
        a = self.att(h).squeeze(-1).masked_fill(mask, -1e4)
        w = torch.softmax(a, dim=1)
        out = (w.unsqueeze(-1) * h).sum(1) + self.len_proj(torch.log1p(lengths.float())[:, None] / 5)
        return (out, w) if return_attn else out


RELATIONS = ["cob_shared", "cob_partner_wins", "idn_contact", "idn_file", "idn_file_tender"]
IDENTITY_RELATIONS = {"idn_contact", "idn_file", "idn_file_tender"}


class GraphEncoder(nn.Module):
    """Relational GCN (Schlichtkrull et al. 2018) over typed, edge-attribute-weighted firm relations:
        h <- LN(h + Dropout(GELU(W_0 h + sum_r W_r A_r h)))
    A_r is the row-normalised adjacency of relation r (mean aggregation). Relations:
      cob_shared        co-bidding, weight = log(1 + shared lots)
      cob_partner_wins  co-bidding, weight = share of shared lots the NEIGHBOUR won (cover-bidding / rotation)
      idn_contact       shared e-mail / phone / contact person / street address
      idn_file          identical bid file reused across tenders
      idn_file_tender   byte-identical file inside the same tender
    Implemented with sparse matrix products (≈ 30 ms per forward+backward on 60k nodes / 1.4M edges on
    Apple-silicon MPS, against ≈ 3.7 s for an edge-attributed GATv2 layer)."""

    def __init__(self, h: int, layers: int, dropout: float, relations: list[str]):
        super().__init__()
        self.relations = relations
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.ModuleDict({"self": nn.Linear(h, h), "norm": nn.LayerNorm(h),
                                              **{r: nn.Linear(h, h, bias=False) for r in relations}}))
        self.dropout = dropout

    def forward(self, h, g):
        for lay in self.layers:
            m = lay["self"](h)
            for r in self.relations:
                m = m + lay[r](torch.sparse.mm(g[r], h))
            h = lay["norm"](h + F.dropout(F.gelu(m), self.dropout, self.training))
        return h


class CartelNet(nn.Module):
    def __init__(self, arch: str, d_tab: int, d_tok: int, n_cpv: int, n_reg: int, max_len: int, cfg: dict,
                 use_ident: bool = True):
        super().__init__()
        self.branches = ARCHS[arch]
        h, dr = cfg["hidden"], cfg["dropout"]
        width = 0
        if "tab" in self.branches:
            self.tab = TabEncoder(d_tab, h, dr)
            width += h
        if "graph" in self.branches:
            rels = [r for r in RELATIONS if use_ident or r not in IDENTITY_RELATIONS]
            self.graph = GraphEncoder(h, cfg["gnn_layers"], dr, rels)
            width += h
        if "seq" in self.branches:
            self.seq = SeqEncoder(d_tok, n_cpv, n_reg, max_len, cfg["d_seq"], cfg["heads"], cfg["seq_layers"], dr)
            width += cfg["d_seq"]
        self.head = nn.Sequential(nn.Linear(width, h), nn.GELU(), nn.Dropout(dr), nn.Linear(h, 1))

    def node_states(self, x_all, g):
        """Full-graph states (n, 2h) for graph models; None otherwise (the MLP encodes batch rows only)."""
        if "graph" not in self.branches:
            return None
        t = self.tab(x_all)
        return torch.cat([t, self.graph(t, g)], 1)

    def forward(self, idx, node_h=None, x_all=None, seq=None, return_attn: bool = False):
        parts, attn = [], None
        if node_h is not None:
            parts.append(node_h[idx])
        elif "tab" in self.branches:
            parts.append(self.tab(x_all[idx]))
        if "seq" in self.branches:
            out = self.seq(*seq, return_attn=return_attn)
            if return_attn:
                out, attn = out
            parts.append(out)
        logit = self.head(torch.cat(parts, 1)).squeeze(-1)
        return (logit, attn) if return_attn else logit


def loss_fn(kind: str, logit, y, pos_weight: float):
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(logit, y)
    if kind == "bce_pw":
        return F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(pos_weight, device=logit.device))
    if kind == "focal":                                    # Lin et al. (2017), gamma = 2, alpha = 0.75 on positives
        p = torch.sigmoid(logit)
        ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
        pt = p * y + (1 - p) * (1 - y)
        alpha = 0.75 * y + 0.25 * (1 - y)
        return (alpha * (1 - pt) ** 2 * ce).mean() * 10
    raise ValueError(kind)
