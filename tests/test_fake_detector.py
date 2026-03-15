"""Unit tests for fake detector (core.fake_detector)."""
import pytest
from core.fake_detector import is_likely_fake


def test_is_likely_fake_placeholder():
    """Placeholder: fake detector returns (False, 0.0, reason)."""
    is_fake, conf, reason = is_likely_fake({})
    assert is_fake is False
    assert 0 <= conf <= 1
    assert isinstance(reason, str)
