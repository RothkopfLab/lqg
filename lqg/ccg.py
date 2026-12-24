import numpy as np
from scipy.signal import fftconvolve
from scipy.optimize import curve_fit


def xcorr(x, y, maxlags=60, normed=True):
    """Compute cross correlation between two arrays along last axis of an array,
    treating other axes as batch dimensions

    Args:
        x, y: arrays of same dimensions
        maxlags: cutoff
        normed: normalize the correlations

    Returns:
        lags, correlations
    """
    Nx = x.shape[-1]

    correls = fftconvolve(x, y[..., ::-1], mode="full", axes=-1)

    if normed:
        correls = (
            correls
            / np.sqrt(np.sum(x * x, axis=-1) * np.sum(y * y, axis=-1))[..., None]
        )

    if maxlags is None:
        maxlags = Nx - 1

    if maxlags >= Nx or maxlags < 1:
        raise ValueError("maxlags must be None or strictly " "positive < %d" % Nx)

    lags = np.arange(-maxlags, maxlags + 1)

    correls = correls[..., Nx - 1 - maxlags : Nx + maxlags]
    return lags, correls


def dog(x, a1, a2, mu1, mu2, sigma1, sigma2):
    """Difference of two Gaussians, used to fit cross-correlograms (CCGs).

    The model follows the Gaussian fits to CCGs in continuous target-tracking:
    Bonnen K, Burge J, Yates J, Pillow J, Cormack LK (2015) Continuous
    psychophysics: Target-tracking to measure visual sensitivity. Journal of
    Vision 15(3):14. https://doi.org/10.1167/15.3.14
    """
    g = a1 / (sigma1 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x - mu1) ** 2 / sigma1**2)
    h = a2 / (sigma2 * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x - mu2) ** 2 / sigma2**2)

    return g - h


def skewed_gabor(x, a, mu, sigma1, sigma2, w):
    """Skewed Gabor burst with separate envelopes on either side of its center.

    The model follows the skewed Gabor fits to CCGs in continuous tracking:
    Bonnen K, Huk AC, Cormack LK (2017) Dynamic mechanisms of visually guided
    3D motion tracking. Journal of Neurophysiology 118(3):1515-1531.
    https://doi.org/10.1152/jn.00831.2016
    """
    # f = np.zeros_like(x)
    f = (x >= mu) * a * np.exp(-0.5 * (x - mu) ** 2 / sigma1**2) * np.sin(
        2 * np.pi * w * (x - mu)
    ) + (x < mu) * a * np.exp(-0.5 * (x - mu) ** 2 / sigma2**2) * np.sin(
        2 * np.pi * w * (x - mu)
    )

    return f


def _peak_estimate(x, y):
    """Estimate position, height and width of the main peak of a profile.

    Returns ``(mu, height, sigma)``: the position of the maximum, its value,
    and a width estimate from the full width at half maximum.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    i_max = int(np.argmax(y))
    mu = x[i_max]
    height = y[i_max]
    above = x[y >= 0.5 * height]
    if above.size > 1:
        sigma = (above[-1] - above[0]) / 2.0
    else:
        sigma = (x[-1] - x[0]) / 10.0
    return mu, height, max(sigma, 1e-3)


def _fit_with_starts(model, x, y, starts, **kwargs):
    """Fit ``model`` from multiple starting points and keep the best result.

    Starts that fail to converge are skipped; the fit with the lowest
    squared residual is returned.
    """
    best_params, best_sse = None, np.inf
    for start in starts:
        try:
            params = curve_fit(model, x, y, p0=start, **kwargs)[0]
        except (RuntimeError, ValueError):
            continue
        sse = float(np.sum((model(x, *params) - y) ** 2))
        if sse < best_sse:
            best_params, best_sse = params, sse
    if best_params is None:
        raise RuntimeError("All starting points failed to converge")
    return best_params


def fit_dog(x, y, p0=None):
    """Fit a difference-of-Gaussians profile to data.

    The profile model follows the CCG fits of Bonnen et al. (2015); see `dog`
    for the full citation.

    Args:
        x: lag axis of the empirical profile
        y: empirical profile values
        p0: optional starting parameters. By default the fit is run from a
            data-driven start (peak and trough position and height) and from
            the default all-ones start, keeping the best result.

    Returns:
        dict: fitted parameters
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if p0 is None:
        mu1, height, sigma1 = _peak_estimate(x, y)
        i_min = int(np.argmin(y))
        mu2 = x[i_min]
        depth = -y[i_min]
        sigma2 = sigma1
        if depth <= 0:
            mu2 = mu1 + sigma1
            depth = 0.1 * abs(height)
        norm = np.sqrt(2 * np.pi)
        data_p0 = np.array(
            [
                height * sigma1 * norm,
                depth * sigma2 * norm,
                mu1,
                mu2,
                sigma1,
                sigma2,
            ]
        )
        starts = [data_p0, np.ones(6)]
    else:
        starts = [p0]
    params = _fit_with_starts(dog, x, y, starts, maxfev=10000)
    return dict(
        a1=params[0],
        a2=params[1],
        mu1=params[2],
        mu2=params[3],
        sigma1=params[4],
        sigma2=params[5],
    )


def fit_skewed_gabor(x, y, p0=None):
    """Fit a skewed Gabor profile to data.

    The profile model follows the skewed Gabor CCG fits of Bonnen et al.
    (2017); see `skewed_gabor` for the full citation.

    Args:
        x: lag axis of the empirical profile
        y: empirical profile values
        p0: optional starting parameters. By default the fit is run from a
            data-driven start (center, amplitude and frequency estimated from
            the profile) and from the previous default start, keeping the best
            result.

    Returns:
        dict: fitted parameters
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    lower = np.array([0.0, 0.0, 0.1, 0.1, 0.1])
    upper = np.array([1.0, 50.0, 50.0, 50.0, 5.0])
    if p0 is None:
        i_max = int(np.argmax(y))
        i_min = int(np.argmin(y))
        mu = 0.5 * (x[i_max] + x[i_min])
        amp = 0.5 * (y[i_max] - y[i_min])
        d = abs(x[i_min] - x[i_max])
        w = 1.0 / (2.0 * d) if d > 0 else 1.0
        sigma = max(d, (x[-1] - x[0]) / 20.0)
        data_p0 = np.clip([amp, mu, sigma, sigma, w], lower + 1e-6, upper - 1e-6)
        starts = [data_p0, np.array([0.5, 1.0, 5.0, 2.0, 1.0])]
    else:
        starts = [p0]
    params = _fit_with_starts(
        skewed_gabor,
        x,
        y,
        starts,
        max_nfev=5000,
        method="trf",
        bounds=(lower, upper),
    )
    return dict(
        a=params[0], mu=params[1], sigma1=params[2], sigma2=params[3], w=params[4]
    )
