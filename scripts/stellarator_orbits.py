"""First-step fast-particle orbit study in a model stellarator.

Integrates full-orbit Boris trajectories of fast ions (keV-MeV) in the
StellaratorField and records whether they are confined or lost (r > a).
Produces poloidal-projection and 3D orbit figures.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from src.particles import Particle
from src.stellarator import StellaratorField
from src.integrators import boris_step

E_CHARGE = 1.6021766e-19
ALPHA_M = 6.644657e-27
ALPHA_Q = 2 * E_CHARGE
DEUT_M = 3.343583e-27
DEUT_Q = E_CHARGE


def fast_particle(mass, charge, energy_eV, pitch, R0, r0, theta0):
    v = np.sqrt(2 * energy_eV * E_CHARGE / mass)
    R = R0 + r0 * np.cos(theta0)
    Z = r0 * np.sin(theta0)
    # local field direction set later by caller; here build v in (perp, para) at phi=0
    return mass, charge, v, np.array([R, 0.0, Z])


def integrate_orbit(field, mass, charge, v, x0, pitch, t_max=1e-4, gyro_res=40):
    B0 = field(*x0)
    Bmag = np.linalg.norm(B0)
    b = B0 / Bmag
    # perpendicular direction in poloidal plane
    eR = np.array([x0[0], x0[1], 0.0])
    eR = eR / np.linalg.norm(eR)
    perp = eR - np.dot(eR, b) * b
    if np.linalg.norm(perp) < 1e-8:
        perp = np.array([0.0, 0.0, 1.0])
        perp = perp - np.dot(perp, b) * b
    perp = perp / np.linalg.norm(perp)
    v_para = pitch * v
    v_perp = np.sqrt(max(v * v - v_para * v_para, 0.0))
    vel = v_para * b + v_perp * perp
    p = Particle(charge, mass, x0, vel)

    omega = charge * Bmag / mass
    dt = 2 * np.pi / (omega * gyro_res)
    n_max = int(t_max / dt)

    traj = [p.position.copy()]
    lost = False
    e = lambda x, y, z: np.zeros(3)
    for i in range(n_max):
        p = boris_step(field, e, p, dt)
        traj.append(p.position.copy())
        if field.minor_radius(*p.position) > field.a:
            lost = True
            break
    return np.array(traj), lost, (i + 1) * dt


def main():
    os.makedirs("figures", exist_ok=True)
    field = StellaratorField(B0=5.0, R0=10.0, a=1.0, Psi=0.6, l=2, h=5)
    R0 = field.R0

    # 3.5 MeV alpha, several pitch angles
    pitches = [0.9, 0.6, 0.3, 0.05]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    results = []
    for ax, pitch in zip(axes.flat, pitches):
        mass, charge, v, x0 = fast_particle(ALPHA_M, ALPHA_Q, 3.5e6, pitch, R0, 0.5, 0.0)
        traj, lost, t = integrate_orbit(field, mass, charge, v, x0, pitch)
        R = np.sqrt(traj[:, 0] ** 2 + traj[:, 1] ** 2)
        Z = traj[:, 2]
        ax.plot(R - R0, Z, lw=0.5)
        # last closed surface
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(field.a * np.cos(th), field.a * np.sin(th), "k--", lw=0.8)
        status = "lost" if lost else "confined"
        ax.set_title(f"3.5 MeV α, ξ={pitch}: {status} (t={t*1e6:.1f} μs)")
        ax.set_xlabel("R - R0 [m]")
        ax.set_ylabel("Z [m]")
        ax.set_aspect("equal")
        results.append((pitch, status, t))
    fig.suptitle("仿星器（l=2, h=5 模型位型）中 3.5 MeV α 粒子轨道", y=1.0)
    fig.tight_layout()
    fig.savefig("figures/stellarator_alpha_orbits.png", dpi=200)
    plt.close(fig)

    # 3D of one confined and one lost
    fig = plt.figure(figsize=(14, 6))
    for k, pitch in enumerate([0.9, 0.05]):
        mass, charge, v, x0 = fast_particle(ALPHA_M, ALPHA_Q, 3.5e6, pitch, R0, 0.5, 0.0)
        traj, lost, t = integrate_orbit(field, mass, charge, v, x0, pitch)
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], lw=0.4)
        ax.set_title(f"ξ={pitch}: {'lost' if lost else 'confined'}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
    fig.tight_layout()
    fig.savefig("figures/stellarator_3d.png", dpi=200)
    plt.close(fig)

    # Energy dependence of loss (fixed pitch), and confined-vs-lost contrast
    energies = [(DEUT_M, DEUT_Q, 1e4, "10 keV D"), (DEUT_M, DEUT_Q, 1e5, "100 keV D"),
                (ALPHA_M, ALPHA_Q, 1e6, "1 MeV a"), (ALPHA_M, ALPHA_Q, 3.5e6, "3.5 MeV a")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for pitch, color in [(0.6, "C0"), (0.3, "C1")]:
        ts, es = [], []
        for m, q, E, label in energies:
            mass, charge, v, x0 = fast_particle(m, q, E, pitch, R0, 0.5, 0.0)
            traj, lost, t = integrate_orbit(field, mass, charge, v, x0, pitch, t_max=2e-4)
            ts.append(t * 1e6 if lost else np.nan)
            es.append(E / 1e6)
        axes[0].plot(es, ts, "o-", color=color, label=f"ξ={pitch}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("能量 [MeV]")
    axes[0].set_ylabel("损失时间 [μs]（空=未损失）")
    axes[0].set_title("损失时间随能量变化")
    axes[0].legend()

    for k, (m, q, E, label) in enumerate([energies[1], energies[3]]):
        mass, charge, v, x0 = fast_particle(m, q, E, 0.6, R0, 0.5, 0.0)
        traj, lost, t = integrate_orbit(field, mass, charge, v, x0, 0.6, t_max=2e-4)
        R = np.sqrt(traj[:, 0] ** 2 + traj[:, 1] ** 2)
        axes[1].plot(R - R0, traj[:, 2], lw=0.5, label=f"{label}: {'lost' if lost else 'confined'}")
    th = np.linspace(0, 2 * np.pi, 200)
    axes[1].plot(field.a * np.cos(th), field.a * np.sin(th), "k--", lw=0.8)
    axes[1].set_xlabel("R - R0 [m]")
    axes[1].set_ylabel("Z [m]")
    axes[1].set_title("ξ=0.6：100 keV（约束）vs 3.5 MeV（损失）")
    axes[1].set_aspect("equal")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("figures/stellarator_energy_loss.png", dpi=200)
    plt.close(fig)

    for pitch, status, t in results:
        print(f"pitch={pitch}: {status}, t={t*1e6:.2f} us")


if __name__ == "__main__":
    main()
