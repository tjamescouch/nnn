import torch
from .mask import prng_mask

class SparseDenseLayer(torch.nn.Module):
    """Dense layer with optional random input masking.

    The layer is *permutation‑equivariant*: if you simultaneously reorder the
    **rows** (outputs) and **columns** (inputs) of its weight matrix, the
    computed function is identical provided upstream and downstream tensors
    are permuted the same way.  That property lets us introduce dynamic
    neuron re‑ordering later.
    """

    def __init__(self, in_features: int, out_features: int, *, keep_p: float = 0.1,
                 dtype=torch.float32, device=None):
        super().__init__()
        self.keep_p = float(keep_p)
        self.linear = torch.nn.Linear(in_features, out_features, bias=False,
                                      dtype=dtype, device=device)

    # ---------------------------------------------------------------------
    # Forward
    # ---------------------------------------------------------------------
    def forward(self, x: torch.Tensor, seed: int | None = None):
        """Optionally masks *inputs* with Bernoulli(p).

        • If *seed* is given, the mask is reproducible (use the same seed on
          receiver and sender).
        • If keep_p == 1.0 the call is just `self.linear(x)`.
        """
        if self.keep_p < 1.0:
            if seed is None:
                mask = (torch.rand_like(x, dtype=torch.float32) < self.keep_p).to(x.dtype)
            else:
                mask = prng_mask(x.shape, self.keep_p, seed, device=x.device, dtype=x.dtype)
            x = x * mask
        return self.linear(x)

    # ------------------------------------------------------------------
    # Permutation helper (for neuron re‑ordering experiments)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def permute(self, perm: torch.Tensor) -> None:
        """
        Re-order only the **rows** (output neurons) of the weight matrix.
        Columns are left intact because, for the first layer, they correspond
        to image pixels (784) not hidden neurons.
        """
        w    = self.linear.weight
        perm = perm.to(dtype=torch.long, device=w.device)
        tmp  = w[perm].clone()      # rows-only
        w.copy_(tmp)

