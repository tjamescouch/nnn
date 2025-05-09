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
        self.linear = torch.nn.Linear(in_features, out_features, bias=True,
                                      dtype=dtype, device=device)

    # ---------------------------------------------------------------------
    # Forward
    # ---------------------------------------------------------------------
    def forward(self, x: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        """
        Forward pass with optional Bernoulli input mask.

        Parameters
        ----------
        x : Tensor [B, in_f]       – fp32 for training stability
        seed : int | None          – 64-bit seed for reproducible masking
                                    (use the same seed on receiver if you need
                                    deterministic behaviour).  If None, mask is
                                    drawn from the default RNG.

        Returns
        -------
        Tensor [B, out_f]          – same dtype as layer weights (typically fp32)
        """
        if self.keep_p < 1.0:
            if seed is None:
                mask = (torch.rand_like(x, dtype=torch.float32) < self.keep_p)
            else:
                mask = prng_mask(x.shape, self.keep_p, seed,
                                device=x.device, dtype=torch.float32)
            # cast mask to input dtype (fp32) and apply
            x = x * mask.to(dtype=x.dtype)

        return self.linear(x)  # bias=True, returns fp32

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

