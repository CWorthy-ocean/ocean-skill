"""Version-robust reads of a cartopy projection."""

from __future__ import annotations


def central_longitude(proj) -> float:
    """Return the projection's central longitude.

    cartopy >= 0.26 describes PlateCarree as ``+proj=latlong +pm=<lon>``; older
    versions use ``+proj=eqc +lon_0=<lon>``.
    """
    params = proj.proj4_params
    return params["lon_0"] if "lon_0" in params else params["pm"]
