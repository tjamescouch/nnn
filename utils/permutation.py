"""
Compute a neuron permutation that clusters frequently co-activating units,
so that delta-activation tensors contain long zero runs (compressible).

Algorithm: build a symmetric co-activation matrix C = X Xᵀ (float32),
then apply SciPy’s Reverse Cuthill–McKee (RCM) ordering.  RCM is a fast
bandwidth-reduction heuristic that tends to place highly connected (i.e.
co-active) neurons near each other along the diagonal.

This helper is deliberately stateless and CPU-only; call it after you’ve
logged one epoch of activations on the sender side.

Usage
-----
    import torch
    from nnn.utils.permutation import spectral_perm

    acts = torch.load("acts_epoch0.pt")      # shape (n_samples, n_neurons)
    perm = spectral_perm(acts)               # 1-D LongTensor, len = n_neurons
    torch.save(perm, "perm_epoch1.pt")
"""

from __future__ import annotations
import numpy as np
import torch

def spectral_perm(activations: torch.Tensor) -> torch.LongTensor:
    """
    Parameters
    ----------
    activations : Tensor  [n_samples, n_neurons]  (float16/32/64, on CPU)

    Returns
    -------
    perm : LongTensor     permutation indices (len = n_neurons)
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    if activations.is_cuda:
        activations = activations.cpu()
    A = activations.float()                  # cast to fp32 for matmul
    # Build co-activation matrix (dense, but small: 1024×1024 = 4 MB fp32)
    C = A.T @ A                              # [n_neurons, n_neurons]
    # Convert to CSR; zeros are cheaply skipped by CSR constructor
    C_sparse = sp.csr_matrix(C.numpy())
    perm = reverse_cuthill_mckee(C_sparse, symmetric_mode=True)
    return torch.from_numpy(perm.astype(np.int64))
