"""
Model implementations for the machine learning pipeline.

Model hierarchy:
- Homogeneous, region-only (region node prediction):
    BaseGCN              -- paper-faithful Panagopoulos et al. 2020 (concat skip, GCN)
    BaseGCN_LSTM         -- temporal BaseGCN

- Heterogeneous, multi-task (region + variant + edge prediction):
    VariantGNN           -- heterogeneous bipartite GATv2 with learnable skips
    VariantGNN_LSTM      -- temporal VariantGNN
    AbstractVariantGAT   -- abstract parent (shared decoders, loss, normalization)

- Baselines:
    LastModel            -- persistence
"""

from .persistence import LastModel

from .abstract_gnn_model import AbstractGNNModel

from .abstract_variant_gat import AbstractVariantGAT
from .variant_gnn import VariantGNN
from .variant_gnn_lstm import VariantGNN_LSTM

from .abstract_region_gnn import (
    AbstractRegionGNN,
    AbstractRegionGNN_Snapshot,
    AbstractRegionGNN_LSTM,
)
from .base_gcn import BaseGCN
from .base_gcn_lstm import BaseGCN_LSTM

from .components import (
    MLPPreprocessing,
    VariantGATEncoder,
    HeteroGATBlock,
    GCNBlockSum,
    GATBlock,
    BaseGCNSumEncoder,
    BaseGATEncoder,
    NodeDecoder,
    LinkPredictionDecoder,
    DotProductLinkDecoder,
    EdgeAttributeDecoder,
    CosineLinkDecoder,
    PaperPredictionHead,
)

__all__ = [
    # Models
    "LastModel",
    "AbstractGNNModel",
    "AbstractVariantGAT",
    "VariantGNN",
    "VariantGNN_LSTM",
    "AbstractRegionGNN",
    "AbstractRegionGNN_Snapshot",
    "AbstractRegionGNN_LSTM",
    "BaseGCN",
    "BaseGCN_LSTM",
    # Components
    "MLPPreprocessing",
    "VariantGATEncoder",
    "HeteroGATBlock",
    "GCNBlockSum",
    "GATBlock",
    "BaseGCNSumEncoder",
    "BaseGATEncoder",
    "NodeDecoder",
    "LinkPredictionDecoder",
    "DotProductLinkDecoder",
    "EdgeAttributeDecoder",
    "CosineLinkDecoder",
    "PaperPredictionHead",
]
