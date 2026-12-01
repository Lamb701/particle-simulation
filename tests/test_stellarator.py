import numpy as np
from src.stellarator import StellaratorField


def test_stellarator_divergence_free():
    f = StellaratorField(B0=5.0, R0=10.0, a=1.0, Psi=0.6, l=2, h=5)
    for (x, y, z) in [(10.5, 0.1, 0.2), (9.6, 0.3, -0.4), (10.0, 0.5, 0.5)]:
        dx = 1e-5
        dBx = f(x + dx, y, z)[0] - f(x - dx, y, z)[0]
        dBy = f(x, y + dx, z)[1] - f(x, y - dx, z)[1]
        dBz = f(x, y, z + dx)[2] - f(x, y, z - dx)[2]
        div = (dBx + dBy + dBz) / (2 * dx)
        B = np.linalg.norm(f(x, y, z))
        assert abs(div) / (B / 10.0) < 1e-6


def test_stellarator_minor_radius():
    f = StellaratorField()
    np.testing.assert_allclose(f.minor_radius(10.5, 0.0, 0.0), 0.5, rtol=1e-12)
    np.testing.assert_allclose(f.minor_radius(10.0, 0.0, 0.3), 0.3, rtol=1e-12)
