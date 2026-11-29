"""Compatibility fixes for the legacy abTEM dependency."""

from importlib import import_module

from scipy import special


def _load_abtem():
    if hasattr(special, "sph_harm") or not hasattr(special, "sph_harm_y"):
        return import_module("abtem")

    def sph_harm(m, n, theta, phi):
        # The old theta is azimuthal and the old phi is polar.
        return special.sph_harm_y(n, m, phi, theta)

    # Legacy transitions imports sph_harm by name and retains that reference.
    # Provide it only while loading abTEM's ionization code.
    special.sph_harm = sph_harm
    try:
        abtem = import_module("abtem")
        import_module("abtem.ionization.transitions")
        return abtem
    finally:
        del special.sph_harm


abtem = _load_abtem()
