from math import pi
import pytest
from kplot._knum import KNum

e, q, p = KNum(1, 0), KNum(1, pi), KNum(1, 2 * pi)

def close(x, y):
    return (x._r, x._t) == pytest.approx((y._r, y._t))


def test_number_on_left():
    assert close(2 * q, q * 2)


def test_division():
    assert close(p / q, q)
    assert close(e / q, p)
    assert close(q / 2, KNum(0.5, pi))


def test_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        q / 0
    with pytest.raises(ZeroDivisionError):
        q / KNum(0, 0)


def test_repr():
    assert repr(KNum(2, pi / 2)) == "2j"


def test_add_number():
    assert close(e + 1, 2 * e)
    assert close(1 + e, 2 * e)
