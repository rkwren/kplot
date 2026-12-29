import matplotlib.pyplot as plt
import numpy as np
import pytest

import kplot
from kplot._knum import INF, NAN, ZERO, KNum, e
from kplot._main import _get_k_grid_for_image
from kplot._quantize import quantize, _signed_angle

Z = _get_k_grid_for_image((-2, 2, 400), (-2, 2, 400))

K_ABS = np.vectorize(lambda k: k._r)
K_ANGLE = np.vectorize(lambda k: k._t)
K_ISFINITE = np.vectorize(lambda k: k.isfinite())

def test_off_is_identity():
    assert quantize(Z) is Z


@pytest.mark.parametrize("factor", [2, 3, 10])
def test_abs_steps(factor):
    fz = Z**2
    q = quantize(fz, abs_step_factor=factor)
    # arg is untouched
    mask = K_ABS(fz) > 0
    assert np.allclose(K_ANGLE(q[mask] / fz[mask]), 0.0, atol=1e-12)
    # away from the edges and from the zero, |q| is the (log) band center
    u = np.log(K_ABS(fz)) / np.log(factor)
    uq = np.log(K_ABS(q)) / np.log(factor)
    dist = np.abs(u - np.round(u))
    inner = (dist > 0.1) & (K_ABS(fz) > 0.3)
    assert np.allclose(uq[inner], np.floor(u[inner]) + 0.5)


@pytest.mark.parametrize("n", [4, 7, 16])
def test_arg_steps(n):
    q = quantize(Z, num_arg_steps=n)
    assert np.allclose(K_ABS(q), K_ABS(Z))
    v = K_ANGLE(Z) / (3 * np.pi) * n
    vq = K_ANGLE(q) / (3 * np.pi) * n
    dist = np.abs(v - np.round(v))
    inner = (dist > 0.1) & (K_ABS(Z) > 0.5)
    # sector centers (mod n)
    d = vq[inner] - (np.floor(v[inner]) + 0.5)
    assert np.allclose(d - n * np.round(d / n), 0.0, atol=1e-12)
    # exactly n colors far away from the edges
    centers = np.unique(np.round(np.mod(vq[inner], n), 6))
    assert len(centers) == n


def test_special_values():
    fz = Z.copy()
    fz[0, 0] = ZERO
    fz[0, 1] = INF
    fz[0, 2] = NAN
    q = quantize(fz, num_arg_steps=8, abs_step_factor=2)
    assert q[0, 0] == ZERO
    assert q[0, 1].isinf()
    assert q[0, 2].isnan()
    assert np.all(K_ISFINITE(q[1:]))


def test_constant():
    fz = np.full((10, 10), e * 2)
    q = quantize(fz, num_arg_steps=8, abs_step_factor=2)
    assert np.all(K_ISFINITE(q))


def test_dense_steps_fade_out():
    # fz = c(1/z): concentric bands become denser towards zero
    fz = np.vectorize(
        lambda k: KNum(1, np.pi / k._r)
        if k._r != 0 else NAN
    )(Z)
    q = quantize(fz, num_arg_steps=16)
    near = (K_ABS(Z) < 0.02) & K_ISFINITE(fz)
    difference = _signed_angle(
        K_ANGLE(q[near]) - K_ANGLE(fz[near])
    )
    assert np.allclose(difference, 0)


@pytest.mark.parametrize(
    "kwargs", [{"num_arg_steps": -1}, {"num_arg_steps": 2.5}, {"abs_step_factor": 1}]
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        quantize(Z, **kwargs)


def _colorbar_colors(ax):
    from matplotlib.collections import QuadMesh

    (mesh,) = [c for c in ax.collections if isinstance(c, QuadMesh)]
    cmap = mesh.cmap
    return np.round(cmap(np.linspace(0, 1, cmap.N))[:, :3], 4)


def test_plot_and_colorbars():
    plt.figure()
    kplot.plot(
        lambda z: z**3,
        (-2, 2, 100),
        (-2, 2, 100),
        num_arg_steps=12,
        abs_step_factor=2,
    )
    ax_abs, ax_arg = plt.gcf().axes[1:]
    # the arg colorbar has exactly 12 hues (plus a few antialiasing samples)
    cols, counts = np.unique(_colorbar_colors(ax_arg), axis=0, return_counts=True)
    assert np.sum(counts > 5) == 12
    # the abs colorbar is stepped, too, and labeled around 1 to show the step factor
    cols, counts = np.unique(_colorbar_colors(ax_abs), axis=0, return_counts=True)
    assert np.sum(counts > 5) >= 7
    labels = [t.get_text() for t in ax_abs.get_yticklabels()]
    assert labels == ["$0$", "$\\frac{1}{2}$", "$1$", "$2$", "$\\infty$"]

def _pow3(z):
    return z**3

def test_colorbars_unquantized():
    plt.figure()
    kplot.plot(_pow3, (-1, 1, 50), (-1, 1, 50))
    ax_abs, ax_arg = plt.gcf().axes[1:]
    _, counts = np.unique(_colorbar_colors(ax_arg), axis=0, return_counts=True)
    assert np.all(counts <= 2)


def test_abs_ticks_unquantized():
    plt.figure()
    kplot.plot(_pow3, (-1, 1, 50), (-1, 1, 50))
    ax_abs = plt.gcf().axes[1]
    labels = [t.get_text() for t in ax_abs.get_yticklabels()]
    assert labels == ["$0$", "$1$", "$\\infty$"]
    assert np.allclose(ax_abs.get_yticks(), [0.0, 0.5, 1.0])


@pytest.mark.parametrize(
    "base,expected",
    [
        (2, ["$\\frac{1}{2}$", "$1$", "$2$"]),
        (1.5, ["$\\frac{1}{1.5}$", "$1$", "$1.5$"]),
        (10, ["$\\frac{1}{10}$", "$1$", "$10$"]),
        (1e10, ["$10^{-10}$", "$1$", "$10^{10}$"]),
    ],
)
def test_abs_ticks_quantized(base, expected):
    plt.figure()
    kplot.plot(_pow3, (-1, 1, 50), (-1, 1, 50), abs_step_factor=base)
    ax_abs = plt.gcf().axes[1]
    labels = [t.get_text() for t in ax_abs.get_yticklabels()]
    assert labels == ["$0$", *expected, "$\\infty$"]
    # symmetric around |f| = 1 in the middle of the bar
    ticks = ax_abs.get_yticks()
    assert np.isclose(ticks[2], 0.5) and np.isclose(ticks[1] + ticks[3], 1.0)
