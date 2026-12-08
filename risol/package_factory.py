"""Builds the property package a model asks for (``environment.propertyPackage``): the one place that knows which class runs which id."""
from __future__ import annotations

from . import packages
from .simdata import Component
from .thermo_pkg import PackageError, PropertyPackage, package_code


def make_package(components: list[Component], name: str, peneloux: bool = True):
    """A property package object for ``name``. Raises ``PackageError`` for a declared-only package without a fallback, or for
    parameters that are missing (the message says which)."""
    info = packages.resolve(name)
    if info is not None and info.status == "declared" and not info.fallback:
        raise PackageError(f"Property package \"{info.id}\" is declared but not implemented ({info.limits})")
    code, _ = package_code(name)
    if code in ("AMINE", "SOUR"):
        from .reactive import make_reactive_package  # stage E3 reactive packages

        return make_reactive_package(components, code)
    return PropertyPackage(components, name if code != "PR" or info is not None else "Peng-Robinson", peneloux=peneloux)
