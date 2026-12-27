import numpy as np

import kplot

def test_basic():
    def f(z):
        return np.sin(z**3) / z

    kplot.plot(f, (-2.0, +2.0, 400), (-2.0, +2.0, 400))


def test_keyword_only():
    import pytest

    with pytest.raises(TypeError):
        kplot.plot(np.sin, (-1, 1, 20), (-1, 1, 20), 8)