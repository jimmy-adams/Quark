#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for environment variable utilities in testing_utils.py."""

import os

import pytest

from quark.common.utils.testing_utils import set_environment_variables, with_env


def test_set_env_vars_basic():
    """Test basic environment variable setting and restoration."""
    assert os.getenv("TEST_VAR_1") is None

    with set_environment_variables(TEST_VAR_1="value1"):
        assert os.getenv("TEST_VAR_1") == "value1"

    assert os.getenv("TEST_VAR_1") is None


def test_set_env_vars_multiple():
    """Test setting multiple environment variables."""
    with set_environment_variables(VAR1="val1", VAR2="val2", VAR3="val3"):
        assert os.getenv("VAR1") == "val1"
        assert os.getenv("VAR2") == "val2"
        assert os.getenv("VAR3") == "val3"

    assert os.getenv("VAR1") is None
    assert os.getenv("VAR2") is None
    assert os.getenv("VAR3") is None


def test_set_env_vars_preserves_existing():
    """Test that existing variables are preserved and restored."""
    os.environ["EXISTING_VAR"] = "original"

    with set_environment_variables(EXISTING_VAR="modified"):
        assert os.getenv("EXISTING_VAR") == "modified"

    assert os.getenv("EXISTING_VAR") == "original"

    del os.environ["EXISTING_VAR"]


def test_set_env_vars_unset_with_none():
    """Test unsetting variables with None."""
    os.environ["TO_UNSET"] = "value"

    with set_environment_variables(TO_UNSET=None):
        assert os.getenv("TO_UNSET") is None

    assert os.getenv("TO_UNSET") == "value"

    del os.environ["TO_UNSET"]


def test_set_env_vars_unset_nonexistent_with_none():
    """Test unsetting a variable that doesn't exist."""
    # Ensure variable doesn't exist
    assert os.getenv("NONEXISTENT_VAR") is None

    # Try to unset it (should not raise error)
    with set_environment_variables(NONEXISTENT_VAR=None):
        assert os.getenv("NONEXISTENT_VAR") is None

    # Still shouldn't exist
    assert os.getenv("NONEXISTENT_VAR") is None


def test_set_env_vars_restore_none():
    """Test restoring a variable that was originally None (didn't exist)."""
    # Ensure variable doesn't exist initially
    assert os.getenv("NEW_VAR") is None

    # Set it temporarily
    with set_environment_variables(NEW_VAR="temporary"):
        assert os.getenv("NEW_VAR") == "temporary"

    # Should be removed (restored to None/nonexistent)
    assert os.getenv("NEW_VAR") is None


def test_set_env_vars_exception_handling():
    """Test that variables are restored even on exception."""
    os.environ["EXCEPTION_VAR"] = "original"

    with pytest.raises(ValueError), set_environment_variables(EXCEPTION_VAR="modified"):
        assert os.getenv("EXCEPTION_VAR") == "modified"
        raise ValueError("Test exception")

    assert os.getenv("EXCEPTION_VAR") == "original"

    del os.environ["EXCEPTION_VAR"]


def test_set_env_vars_exception_with_none():
    """Test that unsetting is restored even on exception."""
    os.environ["EXCEPTION_UNSET"] = "original"

    with pytest.raises(RuntimeError), set_environment_variables(EXCEPTION_UNSET=None):
        assert os.getenv("EXCEPTION_UNSET") is None
        raise RuntimeError("Test exception")

    # Should be restored to original value
    assert os.getenv("EXCEPTION_UNSET") == "original"

    del os.environ["EXCEPTION_UNSET"]


def test_set_env_vars_nested():
    """Test nested context managers."""
    with set_environment_variables(OUTER="outer_value"):
        assert os.getenv("OUTER") == "outer_value"

        with set_environment_variables(INNER="inner_value", OUTER="modified"):
            assert os.getenv("OUTER") == "modified"
            assert os.getenv("INNER") == "inner_value"

        # Inner context restored OUTER
        assert os.getenv("OUTER") == "outer_value"
        assert os.getenv("INNER") is None

    assert os.getenv("OUTER") is None


def test_set_env_vars_mixed_existing_and_new():
    """Test setting a mix of existing and new variables."""
    # Set one existing variable
    os.environ["EXISTING"] = "original"

    # Mix existing modification with new variable
    with set_environment_variables(EXISTING="modified", NEW="new_value"):
        assert os.getenv("EXISTING") == "modified"
        assert os.getenv("NEW") == "new_value"

    # Existing should be restored, new should be removed
    assert os.getenv("EXISTING") == "original"
    assert os.getenv("NEW") is None

    del os.environ["EXISTING"]


def test_set_env_vars_mixed_set_and_unset():
    """Test setting some vars and unsetting others in same context."""
    os.environ["TO_UNSET"] = "original"
    os.environ["TO_MODIFY"] = "original"

    with set_environment_variables(TO_UNSET=None, TO_MODIFY="modified", NEW_VAR="new"):
        assert os.getenv("TO_UNSET") is None
        assert os.getenv("TO_MODIFY") == "modified"
        assert os.getenv("NEW_VAR") == "new"

    # Verify restoration
    assert os.getenv("TO_UNSET") == "original"
    assert os.getenv("TO_MODIFY") == "original"
    assert os.getenv("NEW_VAR") is None

    del os.environ["TO_UNSET"]
    del os.environ["TO_MODIFY"]


@with_env(DECORATOR_VAR="decorator_value")
def test_with_env_decorator():
    """Test the decorator with single variable."""
    assert os.getenv("DECORATOR_VAR") == "decorator_value"


@with_env(VAR1="value1", VAR2="value2", VAR3="value3")
def test_with_env_decorator_multiple():
    """Test the decorator with multiple variables."""
    assert os.getenv("VAR1") == "value1"
    assert os.getenv("VAR2") == "value2"
    assert os.getenv("VAR3") == "value3"


@with_env(UNSET_VAR=None)
def test_with_env_decorator_unset():
    """Test the decorator with None to unset."""
    assert os.getenv("UNSET_VAR") is None


def test_with_env_decorator_preserves_existing():
    """Test that decorator preserves existing variables."""
    os.environ["PRESERVE_ME"] = "original"

    @with_env(PRESERVE_ME="modified")
    def test_func():
        assert os.getenv("PRESERVE_ME") == "modified"
        return "success"

    result = test_func()
    assert result == "success"
    assert os.getenv("PRESERVE_ME") == "original"

    del os.environ["PRESERVE_ME"]


def test_with_env_decorator_with_args():
    """Test decorator on function with arguments."""

    @with_env(TEST_ARG_VAR="env_value")
    def test_func(arg1, arg2, kwarg1=None):
        assert os.getenv("TEST_ARG_VAR") == "env_value"
        return arg1 + arg2 + (kwarg1 or 0)

    result = test_func(1, 2, kwarg1=3)
    assert result == 6
    assert os.getenv("TEST_ARG_VAR") is None


def test_with_env_decorator_exception():
    """Test that decorator restores on exception."""
    os.environ["DECORATOR_EXCEPTION"] = "original"

    @with_env(DECORATOR_EXCEPTION="modified")
    def test_func():
        assert os.getenv("DECORATOR_EXCEPTION") == "modified"
        raise ValueError("Test exception")

    with pytest.raises(ValueError):
        test_func()

    assert os.getenv("DECORATOR_EXCEPTION") == "original"

    del os.environ["DECORATOR_EXCEPTION"]


def test_decorator_cleanup():
    """Verify decorator cleaned up all test variables."""
    assert os.getenv("DECORATOR_VAR") is None
    assert os.getenv("VAR1") is None
    assert os.getenv("VAR2") is None
    assert os.getenv("VAR3") is None
    assert os.getenv("UNSET_VAR") is None
    assert os.getenv("TEST_ARG_VAR") is None


def test_env_vars_fixture(env_vars):
    """Test the pytest fixture."""
    with env_vars(FIXTURE_VAR="fixture_value"):
        assert os.getenv("FIXTURE_VAR") == "fixture_value"


def test_fixture_cleanup():
    """Verify fixture cleaned up."""
    assert os.getenv("FIXTURE_VAR") is None


def test_empty_context():
    """Test context manager with no variables."""
    with set_environment_variables():
        # Should work fine with no variables
        pass


def test_empty_decorator():
    """Test decorator with no variables."""

    @with_env()
    def test_func():
        return "success"

    result = test_func()
    assert result == "success"
