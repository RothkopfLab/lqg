import numpy as np

from lqg.io import load_tracking_data


def test_load_tracking_data_blob_widths():
    """Check that the Bonnen et al. (2015) blob widths are the published arcmin values."""
    data, blob_widths = load_tracking_data()

    assert np.array_equal(blob_widths, [11, 13, 17, 21, 25, 29])
    assert data.shape[0] == len(blob_widths)
