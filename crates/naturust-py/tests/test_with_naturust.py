"""tools/with_naturust.py runs a script or module with natupy replaced by naturust (SPEC 8.2)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "with_naturust.py"


def run(tmp_path, *args, code=None):
    if code is not None:
        script = tmp_path / "script.py"
        script.write_text(code)
        args = (str(script), *args)
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True, cwd=ROOT)


def test_replaces_every_natupy_module(tmp_path):
    done = run(tmp_path, "a", "b", code=(
        "import sys\n"
        "sys.path.insert(0, 'src')\n"
        "import naturust, naturust.__main__\n"
        "from natupy import SwayModel\n"
        "from natupy.model import SwayModel as model_class\n"
        "from natupy.drive import drive_from_poses\n"
        "from natupy.__main__ import main\n"
        "print(SwayModel is naturust.SwayModel, model_class is naturust.SwayModel,\n"
        "      drive_from_poses is naturust.drive_from_poses, main is naturust.__main__.main, sys.argv[1:], __name__)\n"))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "True True True True ['a', 'b'] __main__"


def test_fails_when_the_replacement_is_undone(tmp_path):
    done = run(tmp_path, code=(
        "import sys\n"
        "for name in [m for m in sys.modules if m == 'natupy' or m.startswith('natupy.')]:\n"
        "    del sys.modules[name]\n"
        "sys.path.insert(0, 'src')\n"
        "import natupy\n"))
    assert done.returncode != 0
    assert "natupy is not naturust" in done.stderr


def test_keeps_the_exit_code_of_the_script(tmp_path):
    assert run(tmp_path, code="raise SystemExit(3)\n").returncode == 3
    assert run(tmp_path, code="raise RuntimeError('boom')\n").returncode == 1


def test_runs_a_module_with_m(tmp_path):
    done = run(tmp_path, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_model.py", "-k", "arm_swing or only_adults")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "2 passed" in done.stdout


def test_qualified_submodule_access_works(tmp_path):
    done = run(tmp_path, code=(
        "import natupy.model, natupy.drive, naturust\n"
        "print(natupy.model.SwayModel is naturust.SwayModel, natupy.drive.arm_swing is naturust.arm_swing)\n"))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "True True"


def test_runs_natupy_as_a_module(tmp_path):
    done = run(tmp_path, "-m", "natupy", "--help")
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("usage: naturust ")


def test_fails_when_one_alias_is_lost(tmp_path):
    done = run(tmp_path, code="import sys\ndel sys.modules['natupy.drive']\n")
    assert done.returncode != 0
    assert "natupy is not naturust" in done.stderr
