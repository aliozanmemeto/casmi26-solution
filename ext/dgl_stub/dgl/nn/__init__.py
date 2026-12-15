import torch.nn as _nn
def expand_as_pair(x, g=None):
    return (x, x) if not isinstance(x, tuple) else x
class _Stub(_nn.Module):
    def __init__(self, *a, **k):
        super().__init__()
        raise RuntimeError('dgl stub: nn module not available')
GraphConv = GINConv = GATConv = SAGEConv = NNConv = EdgeConv = Set2Set = SumPooling = AvgPooling = MaxPooling = GlobalAttentionPooling = _Stub
