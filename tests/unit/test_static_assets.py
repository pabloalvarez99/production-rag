"""The vendored htmx must be the published file, byte for byte.

A truncated copy was once served: the page loaded, the script died on a syntax
error and the query button fell back to a plain form submit that only reloaded
the page. Checking that the file answers 200 cannot see that.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

HTMX = Path(__file__).parents[2] / "src" / "production_rag" / "static" / "htmx.min.js"
# dist/htmx.min.js from the npm package htmx.org@2.0.4.
HTMX_SHA256 = "e209dda5c8235479f3166defc7750e1dbcd5a5c1808b7792fc2e6733768fb447"


def test_vendored_htmx_is_the_published_release() -> None:
    assert hashlib.sha256(HTMX.read_bytes()).hexdigest() == HTMX_SHA256


def test_vendored_htmx_parses() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed; the checksum test still covers the file")
    result = subprocess.run(  # noqa: S603 - resolved executable and fixed arguments
        [node, "--check", str(HTMX)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
