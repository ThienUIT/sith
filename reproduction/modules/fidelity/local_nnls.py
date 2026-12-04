"""Keep SITH's initialization and NNLS updates while batching CPU arithmetic."""

import ctypes
import os
from pathlib import Path

import torch


_LIBRARY = ctypes.CDLL(os.environ.get("SITH_NNLS_LIBRARY", str(Path(__file__).with_name("coordinate_descent.dll"))))
_REFINE = _LIBRARY.refine_nnls
_REFINE.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_float]
_REFINE.restype = None


def batched_nnls(a, b, *, max_iter=100, tol=1e-6):
    assert a.dtype == torch.float32 and b.dtype == torch.float32
    batch, width, _ = a.shape
    gram = torch.bmm(a, a.transpose(1, 2))
    target = torch.bmm(a, b.unsqueeze(-1)).squeeze(-1)
    try:
        lower = torch.linalg.cholesky(gram + 1e-6 * torch.eye(width, device=a.device))
        solution = torch.cholesky_solve(target.unsqueeze(-1), lower).squeeze(-1)
    except RuntimeError:
        solution = torch.zeros((batch, width), device=a.device, dtype=a.dtype)
    gram, target, solution = (tensor.contiguous().cpu() for tensor in (gram, target, solution.clamp_min(0)))
    previous = torch.empty_like(solution)
    _REFINE(gram.data_ptr(), target.data_ptr(), solution.data_ptr(), previous.data_ptr(),
            batch, width, max_iter, tol)
    return solution.to(a.device)
