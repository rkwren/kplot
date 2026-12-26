from math import pi, sin, cos, sqrt, atan2
from typing import Self


class KNum:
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

  def __repr__(self) -> str:
    return f"KNum{self._r}, {self._t}"


    
