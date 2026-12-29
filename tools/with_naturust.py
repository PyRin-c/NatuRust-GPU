"""Run a script or module with natupy replaced by naturust.

python tools/with_naturust.py SCRIPT [ARGS...]
python tools/with_naturust.py -m MODULE [ARGS...]

validate.py and the pytest settings put src/ on sys.path. If the replacement were lost, natupy would be
compared with itself and a broken port would pass, so the replacement is checked before and after the run.
Child processes started by multiprocessing do not inherit it.
"""
import os
import runpy
import sys

import naturust
import naturust.__main__


def replace():
    for name in ("natupy", "natupy.model", "natupy.drive"):
        sys.modules[name] = naturust
    sys.modules["natupy.__main__"] = naturust.__main__


def check():
    natupy = sys.modules.get("natupy")
    if getattr(natupy, "SwayModel", None) is not naturust.SwayModel:
        sys.exit("with_naturust: natupy is not naturust, so the run did not test the port")


def main():
    args = sys.argv[1:]
    if not args or args == ["-m"]:
        sys.exit(__doc__)
    replace()
    check()
    try:
        if args[0] == "-m":
            sys.argv, sys.path[0] = args[1:], os.getcwd()
            runpy.run_module(args[1], run_name="__main__", alter_sys=True)
        else:
            sys.argv, sys.path[0] = args, os.path.dirname(os.path.abspath(args[0]))
            runpy.run_path(args[0], run_name="__main__")
    finally:
        check()


if __name__ == "__main__":
    main()
