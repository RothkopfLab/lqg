import numpy as np

from lqg.ccg import dog, fit_dog, skewed_gabor, fit_skewed_gabor


def test_fit_dog():
    """Check that fit_dog recovers a synthetic DoG profile.

    The DoG parameters are only weakly identifiable from a single profile, so
    the fit is compared by its relative error rather than exact parameters.
    """
    x = np.linspace(-3, 7, 200)
    true_params = dict(a1=1.0, a2=0.9, mu1=1.0, mu2=1.5, sigma1=1.0, sigma2=1.2)
    y = dog(x, **true_params)
    fitted = fit_dog(x, y)
    err = float(np.abs(dog(x, **fitted) - y).max())
    assert err < 0.01 * y.max(), f"max error {err:.2e}; fitted={fitted}"


def test_fit_skewed_gabor():
    """Check that fit_skewed_gabor recovers a synthetic skewed Gabor profile."""
    x = np.linspace(-4, 6, 200)
    true_params = dict(a=1.0, mu=1.0, sigma1=2.0, sigma2=1.0, w=1.0)
    y = skewed_gabor(x, **true_params)
    fitted = fit_skewed_gabor(x, y)
    assert np.allclose(skewed_gabor(x, **fitted), y, atol=1e-6)
    for name, value in true_params.items():
        assert np.isclose(fitted[name], value, atol=1e-3)


def test_fit_dog_far_from_default():
    """Check that fit_dog also converges for parameters far from the default start."""
    x = np.linspace(0, 10, 200)
    true_params = dict(a1=1.0, a2=0.8, mu1=3.0, mu2=6.0, sigma1=1.0, sigma2=1.5)
    y = dog(x, **true_params)
    fitted = fit_dog(x, y)
    assert np.allclose(dog(x, **fitted), y, atol=1e-6)


def test_fit_skewed_gabor_far_from_default():
    """Check that fit_skewed_gabor also converges for parameters far from the default start."""
    x = np.linspace(0, 10, 200)
    true_params = dict(a=1.0, mu=5.0, sigma1=2.0, sigma2=1.0, w=1.0)
    y = skewed_gabor(x, **true_params)
    fitted = fit_skewed_gabor(x, y)
    assert np.allclose(skewed_gabor(x, **fitted), y, atol=1e-6)
    for name, value in true_params.items():
        assert np.isclose(fitted[name], value, atol=1e-3)
