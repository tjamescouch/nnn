import torch
from .mask import prng_mask

class SparseDenseLayer(torch.nn.Module):
    """Dense linear layer that applies a random binary mask to its inputs.
    Also exposes a `permute()` helper so the caller can reorder neurons
    (row + column permutation) without changing the layer’s function.
    """

    def __init__(self, in_features, out_features, keep_p: float = 0.1, dtype=torch.float16):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=dtype)
        self.keep_p = keep_p

    @torch.no_grad()
    def forward(self, x: torch.Tensor, seed: int):
        """Masked forward pass reproducing the exact mask on every peer."""
        mask = prng_mask(x.shape, self.keep_p, seed, x.device, x.dtype)
        x_hat = x * mask / self.keep_p  # rescale so E[x_hat] = x
        return self.linear(x_hat)

    # ---------------------------------------------------------------------
    # NEW: in‑place neuron re‑ordering  ➜  permutation‑equivariant property
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def permute(self, perm):
        """Apply the same row+column permutation to keep the mapping intact.

        Args
        -----
        perm (Sequence[int] | torch.Tensor | numpy.ndarray):
            A permutation of length `out_features`.
        """
        if isinstance(perm, torch.Tensor):
            perm = perm.to(self.linear.weight.device, non_blocking=True)
        #   W' = P W Pᵀ   where P is the permutation matrix.
        w = self.linear.weight.data
        w[:] = w[perm][:, perm]
