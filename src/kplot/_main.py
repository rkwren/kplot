from __future__ import annotations

from typing import Callable, Tuple
from math import pi

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from mpl_toolkits.axes_grid1 import make_axes_locatable

from ._knum import KNum
from ._colors import get_srgb1, scale_abs_inv, scale_log_abs
from ._quantize import _check, quantize


def _get_k_grid_for_image(
    radius: float, steps: Tuple[int, int]
) -> np.ndarray:
    radsteps, angsteps = steps
    assert radius > 0
    assert radsteps > 0
    assert angsteps > 0

    x = np.linspace(-radius, radius, radsteps)
    y = np.linspace(radius, -radius, radsteps)
    X, Y = np.meshgrid(x, y)

    R = np.hypot(X, Y)
    A = np.arctan2(Y, X) % (2 * np.pi) * (3/2)

    return np.frompyfunc(KNum, 2, 1)(R, A)


def _plot_colors(
    fz,
    extent,
    saturation_adjustment: float = 1.28,
):
    rgb_vals = get_srgb1(
        fz,
        saturation_adjustment=saturation_adjustment,
    )

    # set nan values to white
    assert rgb_vals.shape[-1] == 3
    is_nan = np.any(np.isnan(rgb_vals), axis=-1)
    rgb_vals[is_nan] = [1.0, 1.0, 1.0]

    plt.imshow(
        rgb_vals,
        extent=(-extent, extent, -extent, extent),
        # Don't use "nearest" interpolation, it creates color blocking artifacts:
        # <https://github.com/matplotlib/matplotlib/issues/21499>
        # interpolation="nearest",
        origin="upper",
        aspect="equal",
    )


# number of color samples along the colorbars; quantized like an image column with
# this many pixels
_COLORBAR_SAMPLES = 512


def _add_colorbar_arg(cax, saturation_adjustment: float, num_arg_steps: int = 0):
    # arg colorbar
    # create new colormap
    z = np.frompyfunc(KNum, 2, 1)(np.ones(_COLORBAR_SAMPLES), np.linspace(0, 3*np.pi, _COLORBAR_SAMPLES))
    z = quantize(z[:, None], num_arg_steps=num_arg_steps)[:, 0]
    rgb_vals = get_srgb1(
        z,
        abs_scaling=lambda z: np.full_like(z, 0.5),
        saturation_adjustment=saturation_adjustment,
    )
    rgba_vals = np.pad(rgb_vals, ((0, 0), (0, 1)), constant_values=1.0)
    newcmp = colors.ListedColormap(rgba_vals)
    #
    norm = colors.Normalize(vmin=0, vmax=3*np.pi)

    cb1 = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=newcmp), cax=cax)

    cb1.set_label("arg", rotation=0, ha="center", va="top")
    cb1.ax.yaxis.set_label_coords(0.5, -0.03)
    cb1.set_ticks([0, np.pi, 2*np.pi, 3*np.pi])
    cb1.set_ticklabels(
        ["$0$", r"$\pi$", r"$2\pi$", r"$3\pi$"]
    )


def _add_colorbar_abs(cax, abs_step_factor: float = 0):
    # abs colorbar; use the actual (grey) lightness values of the plot
    s = np.linspace(0.0, 1.0, _COLORBAR_SAMPLES)
    r = scale_abs_inv(s)
    r = np.real(quantize(r[:, None].astype(complex), abs_step_factor=abs_step_factor))
    greys = get_srgb1(r[:, 0], saturation_adjustment=0.0, is_knum=False)
    greys = np.pad(greys, ((0, 0), (0, 1)), constant_values=1.0)
    norm = colors.Normalize(vmin=0, vmax=1)
    cb0 = plt.colorbar(
        cm.ScalarMappable(norm=norm, cmap=colors.ListedColormap(greys)),
        cax=cax,
    )
    cb0.set_label("abs", rotation=0, ha="center", va="top")
    cb0.ax.yaxis.set_label_coords(0.5, -0.03)

    # Only label what a reader can actually make out in a colored plot: 0, 1, and
    # infinity, i.e., darker or lighter than the mid-tone. With quantization, the ticks
    # around 1 additionally show the step factor.
    if abs_step_factor:
        ks = [-1, 0, 1]
        cb0.set_ticks(
            [0.0, *scale_log_abs(np.array(ks) * np.log(abs_step_factor)), 1.0]
        )
        labels = [_power_label(abs_step_factor, k) for k in ks]
    else:
        cb0.set_ticks([0.0, 0.5, 1.0])
        labels = ["$1$"]
    cb0.set_ticklabels(["$0$", *labels, "$\\infty$"])


def _power_label(base: float, k: int) -> str:
    """base**k for k in {-1, 0, 1}, e.g., 1/2, 1, 2, or 10^{-10}, 1, 10^{10}."""
    if k == 0:
        return "$1$"
    m = np.log10(base)
    if m >= 2 and m.is_integer():
        return f"$10^{{{int(m) * k}}}$"
    return f"${base:g}$" if k > 0 else f"$\\frac{{1}}{{{base:g}}}$"


def _to_knum(value) -> KNum:
    # pos real values are the e-ray: 2 -> 2e
    return value if isinstance(value, KNum) else KNum(float(value), 0)

def _evaluate(f: Callable[[np.ndarray], np.ndarray], Z: np.ndarray) -> np.ndarray:
    # always pass a flat vector, makes it easier for f(); broadcast so that functions
    # returning a scalar (constants) work, too
    fz = np.asarray(f(Z.ravel()), dtype=object) #object type needed to handle non-numpy KNum
    convert_all_fz = np.frompyfunc(_to_knum, 1, 1)
    fz = convert_all_fz(fz)
    return np.broadcast_to(fz, (Z.size,)).reshape(Z.shape)


def plot(
    f: Callable[[np.ndarray], np.ndarray],
    radius: float,
    steps: Tuple[int, int],
    *,
    num_arg_steps: int = 0,
    abs_step_factor: float = 0,
    add_colorbars: bool | tuple[bool, bool] = True,
    colorbar_pad: tuple[float, float] = (0.2, 0.5),
    add_axes_rays: bool = True,
    saturation_adjustment: float = 1.28,
):
    """Domain coloring plot of f: hue shows arg f, lightness shows |f|.

    f: Function to plot; gets a 1D array of complex values.
    radius: Radius to evaluate around.
    steps (int, int): Number of steps radially and angularly.
    num_arg_steps: Quantize the argument: number of hues per full turn, with edges at
        arg = k * 2 * pi / num_arg_steps. 0 (default): no quantization.
    abs_step_factor: Quantize the absolute value: a new lightness step each time |f|
        grows by this factor, i.e., edges at |f| = abs_step_factor**k. 0 (default):
        no quantization.
    add_colorbars: Add the abs and arg colorbars; a bool or a pair (abs, arg).
    colorbar_pad: Padding of the abs and arg colorbars.
    add_axes_rays: Add rays for e, p, and q.
    saturation_adjustment: Chroma of the colors; 0 gives a grey image.
    """
    Z = _get_k_grid_for_image(radius, steps)
    return _plot(
        Z,
        _evaluate(f, Z),
        radius,
        num_arg_steps=num_arg_steps,
        abs_step_factor=abs_step_factor,
        add_colorbars=add_colorbars,
        colorbar_pad=colorbar_pad,
        add_axes_rays=add_axes_rays,
        saturation_adjustment=saturation_adjustment,
    )


def _plot(
    Z: np.ndarray,
    fz: np.ndarray,
    extent: float,
    *,
    num_arg_steps: int = 0,
    abs_step_factor: float = 0,
    add_colorbars: bool | tuple[bool, bool] = True,
    colorbar_pad: tuple[float, float] = (0.2, 0.5),
    add_axes_rays: bool = True,
    saturation_adjustment: float = 1.28,
):
    assert Z.shape == fz.shape
    _check(num_arg_steps, abs_step_factor)

    _plot_colors(
        quantize(fz, num_arg_steps=num_arg_steps, abs_step_factor=abs_step_factor),
        extent,
        saturation_adjustment=saturation_adjustment,
    )

    if isinstance(add_colorbars, bool):
        add_colorbars = (add_colorbars, add_colorbars)

    ax = plt.gca()
    divider = make_axes_locatable(ax)

    if add_colorbars[0]:
        cax = divider.append_axes("right", size="5%", pad=colorbar_pad[0])
        _add_colorbar_abs(cax, abs_step_factor)

    if add_colorbars[1]:
        # if it's the only colorbar, it gets the first pad
        pad = colorbar_pad[1] if add_colorbars[0] else colorbar_pad[0]
        cax = divider.append_axes("right", size="5%", pad=pad)
        _add_colorbar_arg(cax, saturation_adjustment, num_arg_steps)

    if add_axes_rays:
        for theta in (0, 2 * np.pi / 3, 4 * np.pi / 3):
            line_len = (extent / np.cos(np.pi / 6)) if theta != 0 else extent
            ax.plot(
                [0, line_len * np.cos(theta)],
                [0, line_len * np.sin(theta)],
                color="grey",
                alpha=0.45,  
                linewidth=1,
                zorder=10,   
            )
    
    return plt
