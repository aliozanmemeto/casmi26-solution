"""Minimal DGL stand-in for ms-pred's GLACIER path: supports graph construction with ndata/edata,
edges(), num_nodes(), num_edges() (enough for random-walk positional encodings). Other ops raise."""
import torch


class DGLGraph:
    def __init__(self, src, dst, num_nodes):
        self._src = torch.as_tensor(src, dtype=torch.long)
        self._dst = torch.as_tensor(dst, dtype=torch.long)
        self._n = int(num_nodes)
        self.ndata = {}
        self.edata = {}

    @property
    def device(self):
        return self._src.device

    def num_nodes(self):
        return self._n

    def num_edges(self):
        return int(self._src.numel())

    def edges(self):
        return self._src, self._dst

    def to(self, dev):
        g = DGLGraph(self._src.to(dev), self._dst.to(dev), self._n)
        g.ndata = {k: v.to(dev) for k, v in self.ndata.items()}
        g.edata = {k: v.to(dev) for k, v in self.edata.items()}
        return g


def graph(data, num_nodes=None, **k):
    src, dst = data
    src = torch.as_tensor(src, dtype=torch.long) if len(src) else torch.zeros(0, dtype=torch.long)
    dst = torch.as_tensor(dst, dtype=torch.long) if len(dst) else torch.zeros(0, dtype=torch.long)
    if num_nodes is None:
        num_nodes = int(max(src.max().item(), dst.max().item()) + 1) if len(src) else 0
    return DGLGraph(src, dst, num_nodes)


def batch(*a, **k):
    raise RuntimeError('dgl stub: batch() not available')


from . import nn, function, backend  # noqa
