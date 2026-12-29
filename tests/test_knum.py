from math import inf, pi
import pytest
import numpy as np
from kplot._knum import INF, NAN, ZERO, KNum, e, q, p, j, jq


def close(x, y):
    return (x._r, x._t) == pytest.approx((y._r, y._t))


def test_number_on_left():
    assert close(2 * q, q * 2)


def test_division():
    assert close(p / q, q)
    assert close(e / q, p)
    assert close(q / 2, KNum(0.5, pi))
    assert close(q / -2, q / (2*q))
    assert not close(q / -2, q / (2*jq))

# update div tests to use new np handling
def test_division_by_zero():
    with np.errstate(divide="raise", invalid="raise"):
        with pytest.raises(FloatingPointError):
            q / 0
        with pytest.raises(FloatingPointError):
            q / KNum(0, 0)


def test_division_by_zero_inf():
    with np.errstate(divide="ignore"):
        assert (q / 0).isinf()
        assert (q / KNum(0, 0)).isinf()


def test_repr():
    assert repr(KNum(2, pi / 2)) == "2j"


def test_add_number():
    assert close(e + 1, 2 * e)
    assert close(1 + e, 2 * e)

    # Test negatives
    assert close(-2 + e, q)
    assert close(e + -2, q)
    assert not close(e + -2, e + KNum(-2, 0))


def test_add_cases():
    # In the same sector, vector addition
    assert close(e + j, KNum(2 ** 0.5, pi/4))
    assert close(q + j, KNum(2 ** 0.5, 3 * pi/4))

    # In different sectors, bigger magnitude wins
    assert (q + e) == ZERO
    assert close(2*jq + e, jq)


def test_not_associative():
    assert close((p + e) + q, q)
    assert close(p + (e + q), p)


def test_inf_nan_equality():
    assert INF == KNum(inf, 3)
    assert INF.isinf()
    assert not INF.isfinite()
    assert not INF.isnan()
    assert NAN != NAN
    assert NAN.isnan()
    assert not NAN.isfinite()
    assert not NAN.isinf()
    assert e.isfinite()
    assert not e.isinf()
    assert not e.isnan()


def test_inf_nan_properties():
    assert (INF * q).isinf()
    assert (NAN * q).isnan()
    assert (INF + q).isinf()
    assert (NAN + q).isnan()
    assert (INF / q).isinf()
    assert (NAN / q).isnan()


def test_unit_relations():
    assert close(q * e, q)
    assert close(q * q, p)
    assert close(j * j, q)


def test_distributive():
    a, x, y = KNum(2, 1), KNum(3, 0.5), KNum(1, 2)
    assert close(a * (x + y), a * x + a * y)
