from math import pi, sin, cos, sqrt, atan2, isclose
from typing import Self


class KNum:

  RAYS = {
    0: "e",
    1/3: "η",
    1/2: "j",
    2/3: "μ",
    1: "q",
    4/3: "qη",
    3/2: "jq",
    5/3: "qμ",
    2: "p",
    7/3: "pη",
    5/2: "jp",
    8/3: "pμ",
    3: "e",  # handle rounding
  }

  def __init__(self, r: float, t: float) -> Self:
    """

    """
    if r < 0:
      r *= -1
      t += 1.5*pi
    self._t = t % (3*pi)
    self._r = r


  def __eq__(self, other: Self) -> bool:
    if self._r == 0:
      return other._r == 0

    return self._r == other._r and self._t == other._t


  def __mul__(self, other) -> Self:
    if type(other) == int or type(other) == float:
      return KNum(self._r * other, self._t)
    if type(other) == KNum:
      return KNum(self._r * other._r, self._t + other._t)
    return NotImplemented


  # mul assumes left, send flipped data classes here
  def __rmul__(self, other) -> Self:
    return self * other


  def __truediv__(self, other) -> Self:
    if type(other) == int or type(other) == float:
      return KNum(self._r / other, self._t)
    if type(other) == KNum:
      return KNum(self._r / other._r, self._t - other._t)
    return NotImplemented
  

  def __pow__(self, other) -> Self:
    if type(other) == int or type(other) == float:
      return KNum(self._r ** other, self._t * other)
    return NotImplemented


  def _angle_dif(self, other: Self) -> float:
    diff = self._t - other._t
    if diff > 1.5 * pi:
      return diff - 3 * pi
    if diff < -1.5 * pi:
      return diff + 3 * pi
    return diff


  def __add__(self, other) -> Self:
    if type(other) == int or type(other) == float:  # handle unspecified values as e-ray
      return self + KNum(other, 0)
    if type(other) == KNum:
      diff = self._angle_dif(other)
      if abs(diff) < pi:
        # Convert other to a point relative to self, and then add the amplitude of self and reconvert
        new_x = cos(diff)*other._r + self._r
        new_y = sin(-diff)*other._r
        return KNum(sqrt(new_x ** 2 + new_y ** 2), atan2(new_y, new_x) + self._t)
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


    