# Copyright Iris contributors
#
# This file is part of Iris and is released under the BSD license.
# See LICENSE in the root of the repository for full licensing details.
"""Unit tests for :class:`iris.fileformats.zarr._save_options.SaveStringsConvert`."""

import threading

import pytest

from iris.fileformats.zarr._save_options import SAVE_STRINGS_CONVERT, SaveStringsConvert


@pytest.fixture
def control():
    # A fresh object, so that tests do not depend on the global instance.
    return SaveStringsConvert()


def test_it_is_disabled_by_default(control):
    assert control.settings() == {}


def test_set_updates_existing_settings(control):
    control.set(as_type="U20")
    control.set(fill_masked="")
    assert control.settings() == {"as_type": "U20", "fill_masked": ""}


def test_set_with_no_arguments_changes_nothing(control):
    control.set(as_type="T")
    control.set()
    assert control.settings() == {"as_type": "T"}


def test_keywords_override_the_options_dict(control):
    control.set({"as_type": "U5", "fill_masked": ""}, as_type="T")
    assert control.settings() == {"as_type": "T", "fill_masked": ""}


def test_none_removes_a_setting(control):
    control.set(as_type="U20", fill_masked="")
    control.set(as_type=None)
    assert control.settings() == {"fill_masked": ""}


def test_none_in_the_options_dict_removes_a_setting(control):
    control.set(as_type="U20", fill_masked="")
    control.set({"fill_masked": None})
    assert control.settings() == {"as_type": "U20"}


def test_none_in_kwargs_overrides_the_options_dict(control):
    control.set({"as_type": "U5"}, as_type=None)
    assert control.settings() == {}


def test_removing_an_unset_setting_is_harmless(control):
    control.set(as_type=None)
    assert control.settings() == {}


def test_none_is_never_stored(control):
    control.set(as_type=None, fill_masked="")
    assert None not in control.settings().values()
    assert "None" not in repr(control)


def test_empty_options_leave_settings_unchanged(control):
    control.set(as_type="T")
    control.set({})
    assert control.settings() == {"as_type": "T"}


def test_unknown_keyword_is_rejected(control):
    with pytest.raises(ValueError, match="Unknown options \\['strict'\\]"):
        control.set(strict=True)


def test_in_place_is_not_a_supported_keyword(control):
    with pytest.raises(ValueError, match="Unknown options \\['in_place'\\]"):
        control.set(as_type="T", in_place=True)
    assert control.settings() == {}


def test_context_applies_then_restores_the_previous_settings(control):
    control.set(as_type="U20")
    with control.context(fill_masked=""):
        assert control.settings() == {"as_type": "U20", "fill_masked": ""}
    assert control.settings() == {"as_type": "U20"}


def test_context_restores_the_previous_settings_after_an_error(control):
    control.set(as_type="U20")

    def fail_inside_context():
        with control.context(as_type="T", fill_masked=""):
            raise RuntimeError

    with pytest.raises(RuntimeError):
        fail_inside_context()
    assert control.settings() == {"as_type": "U20"}


def test_settings_are_not_shared_with_other_threads():
    with SAVE_STRINGS_CONVERT.context(as_type="T"):
        seen = []
        thread = threading.Thread(
            target=lambda: seen.append(SAVE_STRINGS_CONVERT.settings())
        )
        thread.start()
        thread.join()
    assert seen == [{}]
