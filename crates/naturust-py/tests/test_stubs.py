"""The .pyi stubs match the installed extension, and the package says it is typed."""
import subprocess
import sys
from importlib import resources

import pytest


def test_package_is_marked_typed():
    assert resources.files("naturust").joinpath("py.typed").is_file()
    assert resources.files("naturust").joinpath("_naturust.pyi").is_file()


def test_stubtest_finds_no_difference():
    pytest.importorskip("mypy")
    done = subprocess.run([sys.executable, "-m", "mypy.stubtest", "naturust", "naturust._naturust"],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
