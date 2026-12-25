"""Get Legacy Surveys images of DESI galaxies."""

import time

from spender.data.desi import DESI


def fetch_cutout(path, ra, dec, size=96, tries=3):
    """Download one Legacy Surveys image as a jpg, unless the file is already there.

    Waits one second after each request, because the server limits the rate.

    Parameters
    ----------
    path : pathlib.Path
        The jpg to write.
    ra, dec : float
        Centre of the image in degrees.
    size : int
        Width and height in pixels of 0.262 arcsec.
    tries : int
        Number of requests before giving up.

    Raises
    ------
    RuntimeError
        If no request returns a jpg.
    """
    if path.exists():
        return
    for _ in range(tries):
        data = DESI.get_image(ra=ra, dec=dec, size=size)
        time.sleep(1)
        if data[:2] == b"\xff\xd8":
            path.write_bytes(data)
            return
    raise RuntimeError(f"{path.name}: no jpg, reply {data[:200]}")
