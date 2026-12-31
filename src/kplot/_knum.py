from math import atan2, cos, inf, isclose, isfinite, isinf, isnan, nan, pi, sin, sqrt
from typing import Self

import numpy as np


class KNum:
    RAYS = {
        0: "e",
        1 / 3: "η",
        1 / 2: "j",
        2 / 3: "μ",
        1: "q",
        4 / 3: "qη",
        3 / 2: "jq",
        5 / 3: "qμ",
        2: "p",
        7 / 3: "pη",
        5 / 2: "jp",
        8 / 3: "pμ",
        3: "e",  # handle rounding
    }

    def __init__(self, r: float, t: float) -> Self:
        """Represents a number of the K manifold in polar coordinates.

        r: The radius. How far the number is from the origin. If this is negative, it is changed to be positive and 1.5π is added to the angle.
        t: The angle. How far counterclockwise from the e line is the number. Modulo between 0 and 3π
        """
        if r < 0:
            r *= -1
            t += 1.5 * pi
        self._t = t % (3 * pi)
        self._r = r

    def __eq__(self, other: Self) -> bool:
        if self.isnan():
            return False

        if self.isinf():
            return other.isinf()

        if isclose(self._r, 0):
            return isclose(other._r, 0)

        return isclose(self._r, other._r) and isclose(self._t, other._t)

    def __mul__(self, other) -> Self:
        if isinstance(other, int) or isinstance(other, float):
            return KNum(self._r * other, self._t)
        if isinstance(other, KNum):
            return KNum(self._r * other._r, self._t + other._t)
        return NotImplemented

    # mul assumes left, send flipped data classes here
    def __rmul__(self, other) -> Self:
        return self * other

    def __truediv__(self, other) -> Self:
        if isinstance(other, int) or isinstance(other, float):
            return KNum(np.divide(self._r, other), self._t)
        if isinstance(other, KNum):
            return KNum(np.divide(self._r, other._r), self._t - other._t)
        return NotImplemented

    def __pow__(self, other) -> Self:
        if isinstance(other, int) or isinstance(other, float):
            return KNum(self._r**other, self._t * other)
        return NotImplemented

    def _angle_dif(self, other: Self) -> float:
        diff = self._t - other._t
        if diff > 1.5 * pi:
            return diff - 3 * pi
        if diff < -1.5 * pi:
            return diff + 3 * pi
        return diff

    def __add__(self, other) -> Self:
        if isinstance(other, int) or isinstance(
            other, float
        ):  # handle unspecified values as e-ray
            return KNum(self._r + other, self._t)
        if isinstance(other, KNum):
            diff = self._angle_dif(other)
            if abs(diff) < pi:
                # Convert other to a point relative to self, and then add the amplitude of self and reconvert
                new_x = cos(diff) * other._r + self._r
                new_y = sin(-diff) * other._r
                return KNum(sqrt(new_x**2 + new_y**2), atan2(new_y, new_x) + self._t)
            if self._r >= other._r:
                return KNum(self._r - other._r, self._t)
            return KNum(other._r - self._r, other._t)
        return NotImplemented

    def __radd__(self, other) -> Self:
        return self + other

    def __repr__(self) -> str:
        if self._r == 0:
            return "0"
        t = self._t / pi
        ray = f"c({t:g})"
        for known, name in self.RAYS.items():
            if isclose(t, known, abs_tol=1e-9):
                ray = name
        if isclose(self._r, 1):
            return ray
        return f"{self._r:g}{ray}"

    def isinf(self) -> bool:
        return isinf(self._r)

    def isnan(self) -> bool:
        return isnan(self._r)

    def isfinite(self) -> bool:
        return isfinite(self._r)


# Constants
ZERO = KNum(0, 0)
NAN = KNum(nan, 0)
INF = KNum(inf, 0)
e = KNum(1, 0)
η = KNum(1, pi / 3)
j = KNum(1, pi / 2)
μ = KNum(1, pi * 2 / 3)
q = KNum(1, pi)
qη = KNum(1, pi * 4 / 3)
jq = KNum(1, pi * 3 / 2)
qμ = KNum(1, pi * 5 / 3)
p = KNum(1, pi * 2)
pη = KNum(1, pi * 7 / 3)
jp = KNum(1, pi * 5 / 2)
pμ = KNum(1, pi * 8 / 3)

# Constructor for numpy uses
KNUM_NP_INIT = np.frompyfunc(KNum, 2, 1)
