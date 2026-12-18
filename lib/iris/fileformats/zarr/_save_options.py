# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""The global control of string conversion when saving to Zarr.

Exposed as :data:`iris.fileformats.zarr.SAVE_STRINGS_CONVERT`.
"""

from __future__ import annotations

import contextlib
import threading


class SaveStringsConvert(threading.local):
    """A control object for string conversion applied when saving to Zarr.

    The object holds a dictionary of keyword arguments for
    :func:`iris.util.convert_strings`. When it is not empty, that conversion is
    applied to the data, coordinates and other components of *every* cube
    written to a Zarr store, before it is written.

    The allowed keywords are ``as_type`` and ``fill_masked``. An empty
    dictionary, the default, disables the conversion. Setting a keyword to
    ``None`` removes it, so ``None`` is never stored.

    The state is held per thread, as for :data:`iris.COMBINE_POLICY`, so a
    setting made in one thread does not affect any other.

    The single global instance is :data:`iris.fileformats.zarr.SAVE_STRINGS_CONVERT`.
    Adjust it with ``SAVE_STRINGS_CONVERT.set(...)``, or temporarily with
    ``with SAVE_STRINGS_CONVERT.context(...)``. Do not replace the instance itself.

    Examples
    --------
    ::

        from iris.fileformats.zarr import SAVE_STRINGS_CONVERT

        SAVE_STRINGS_CONVERT.set(as_type="U20", fill_masked="")
        with SAVE_STRINGS_CONVERT.context(as_type="T"):
            ...  # save cubes to Zarr

    """

    #: The keywords accepted by :func:`iris.util.convert_strings`.
    OPTION_KEYS = ("as_type", "fill_masked")

    def __init__(self):
        """Create the control object, with the conversion disabled."""
        self._kwargs: dict = {}

    def set(self, options: dict | None = None, **kwargs) -> None:
        """Set conversion keywords, updating the existing settings.

        Parameters
        ----------
        options : dict, optional
            Keyword arguments for :func:`iris.util.convert_strings`.
        **kwargs
            Individual keyword arguments, applied after ``options`` and so
            taking precedence.

        Raises
        ------
        ValueError
            If any keyword is not one of :data:`OPTION_KEYS`.

        Notes
        -----
        The given keywords are merged into the current settings, so any
        keyword not given keeps its existing value. A keyword given the value
        ``None`` removes that setting, returning it to the
        :func:`~iris.util.convert_strings` default.

        """
        options_dict = dict(options or {})
        options_dict.update(kwargs)
        bad_keys = [key for key in options_dict if key not in self.OPTION_KEYS]
        if bad_keys:
            msg = f"Unknown options {bad_keys} : valid options are {self.OPTION_KEYS}."
            raise ValueError(msg)

        for key, value in options_dict.items():
            if value is None:
                self._kwargs.pop(key, None)
            else:
                self._kwargs[key] = value

    @contextlib.contextmanager
    def context(self, options: dict | None = None, **kwargs):
        """Return a context manager applying conversion settings within a scope.

        The previous settings are restored on exit. Arguments are as for
        :meth:`set`.

        """
        saved_settings = self.settings()
        try:
            self.set(options, **kwargs)
            yield
        finally:
            self._kwargs = saved_settings

    def settings(self) -> dict:
        """Return a copy of the current conversion keywords, empty if disabled."""
        return dict(self._kwargs)

    def __repr__(self):
        return f"{self.__class__.__name__}({self._kwargs!r})"


#: The control of string conversion when saving to Zarr.
SAVE_STRINGS_CONVERT = SaveStringsConvert()
