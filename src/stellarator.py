"""Model stellarator magnetic field (vacuum, divergence-free by construction).

The poloidal field is derived from a helically-modulated flux function
    psi(r, theta, phi) = Psi * (r/a)^l * cos(l*theta - h*phi),
via B_pol = (grad psi) x (grad phi), which is identically divergence-free.
The toroidal field is B_phi = B0 * R0 / R. With psi_0 = 0 the rotational
transform is supplied by the helical harmonic, as in a classical stellarator.

This is a model configuration (l=2, h=5 helical perturbation), not an
optimized stellarator equilibrium; it is intended for first orbit studies.
"""
import numpy as np

from src.fields import MagneticField


class StellaratorField(MagneticField):
    def __init__(self, B0=5.0, R0=10.0, a=1.0, Psi=0.6, l=2, h=5):
        self.B0 = float(B0)
        self.R0 = float(R0)
        self.a = float(a)
        self.Psi = float(Psi)
        self.l = int(l)
        self.h = int(h)

    def __call__(self, x, y, z):
        x, y, z = float(x), float(y), float(z)
        R = np.sqrt(x * x + y * y)
        if R < 1e-12:
            raise ValueError("StellaratorField undefined on symmetry axis R=0")
        phi = np.arctan2(y, x)
        dR = R - self.R0
        r = np.sqrt(dR * dR + z * z)
        theta = np.arctan2(z, dR)

        l, h, a, Psi = self.l, self.h, self.a, self.Psi
        u = l * theta - h * phi
        rn = r / a
        psi_r = Psi * l * rn ** (l - 1) / a * np.cos(u)
        psi_theta = -Psi * rn ** l * l * np.sin(u)

        if r > 1e-12:
            psi_R = psi_r * dR / r - psi_theta * z / (r * r)
            psi_Z = psi_r * z / r + psi_theta * dR / (r * r)
        else:
            psi_R = 0.0
            psi_Z = 0.0

        B_R = -psi_Z / R
        B_Z = psi_R / R
        B_phi = self.B0 * self.R0 / R

        c, s = np.cos(phi), np.sin(phi)
        Bx = B_R * c - B_phi * s
        By = B_R * s + B_phi * c
        return np.array([Bx, By, B_Z])

    def minor_radius(self, x, y, z):
        R = np.sqrt(x * x + y * y)
        return np.sqrt((R - self.R0) ** 2 + z * z)
