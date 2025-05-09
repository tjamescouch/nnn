import torch
from .mask import prng_mask

class SparseDenseLayer(torch.nn.Module):
    """Dense linear layer with optional input masking.

    * During **training** on the sender side you call `layer(x, seed)` where
      `seed` is an int you will transmit alongside Δ‑activations. The layer
      internally generates a Bernoulli mask with keep‑prob `self.keep_p` so
      both peers can recreate the same sparsified inputs.
    * On the receiver side you call `layer(x_reconstructed)`, omitting the
      seed; the already‑masked tensor just flows through.

    The layer is permutation‑equivariant: `permute(perm)` applies the same
    row+col permutation to weights (and bias) so upstream/downstream tensors
    can be reordered consistently.
    """

    def __init__(self, in_features: int, out_features: int, *, keep_p: float = 0.1, dtype=torch.float16):
        super().__init__()
        self.keep_p = float(keep_p)
        self.linear = torch.nn.Linear(in_features, out_features, bias=True, dtype=dtype)
        self._last_mask = None  # cached for debugging/inspection

    # ---------------------------------------------------------------------
    # forward pass
    # ---------------------------------------------------------------------
    def forward(self, x: torch.Tensor, seed: int | None = None) -> torch.Tensor:  # noqa: D401,E501
        """Optionally apply a PRNG mask (if *seed* is given) then dense mat‑mul."""
        if seed is not None:
            mask = prng_mask(x.shape, self.keep_p, seed, x.device, x.dtype)
            self._last_mask = mask
            x = x * mask
        return self.linear(x)

    # ------------------------------------------------------------------
    # permutation helper
    # ------------------------------------------------------------------
    @torch.no_grad()
    def permute(self, perm: torch.Tensor | list[int]):
        """Row+col permute the weight matrix (and bias) in‑place."""
        perm = torch.as_tensor(perm, device=self.linear.weight.device, dtype=torch.long)
        w = self.linear.weight
        b = self.linear.bias
        w.copy_(w[perm][:, perm])
        if b is not None:
            b.copy_(b[perm])
