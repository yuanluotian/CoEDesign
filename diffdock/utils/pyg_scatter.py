from __future__ import annotations
# DiffDock sum/mean compatibility based on PyG native scatter.
# No torch_scatter import or compiled extension required.
from torch_geometric.utils import scatter as _pyg_scatter


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
    if out is not None:
        raise NotImplementedError("out= is not used by CoEDesign DiffDock")
    reduce = "sum" if reduce == "add" else reduce
    if reduce not in ("sum", "mean"):
        raise ValueError(f"Unsupported reduction {reduce!r}; expected sum or mean")
    return _pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim=dim, out=out, dim_size=dim_size, reduce="mean")
