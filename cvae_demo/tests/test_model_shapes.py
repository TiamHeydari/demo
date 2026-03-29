import numpy as np
import torch

from cvae_project.model import ConditionalVAE


def test_cvae_forward_shapes() -> None:
    n, x_dim, c_dim, z_dim = 8, 32, 5, 4
    model = ConditionalVAE(x_dim=x_dim, c_dim=c_dim, z_dim=z_dim)

    x = torch.from_numpy(np.random.randn(n, x_dim).astype(np.float32))
    c = torch.from_numpy(np.random.randn(n, c_dim).astype(np.float32))

    xhat, mu, logvar = model(x, c)

    assert xhat.shape == (n, x_dim)
    assert mu.shape == (n, z_dim)
    assert logvar.shape == (n, z_dim)
