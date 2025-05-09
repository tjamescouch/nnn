import torch

def prng_mask(shape, p, seed, device, dtype=torch.float32):
    """Generate a Bernoulli mask reproducibly on the given device."""
    g = torch.Generator(device)
    g.manual_seed(int(seed))
    return (torch.rand(shape, generator=g, device=device, dtype=dtype) < p)
