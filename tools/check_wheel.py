"""Check that a naturust wheel ships its licences and type information and installs no command (SPEC 1.3, 8.4)."""
import configparser
import re
import sys
import zipfile

REQUIRED = {
    "LICENSE": r"[^/]+\.dist-info/licenses/LICENSE",
    "THIRD_PARTY_NOTICES.md": r"[^/]+\.dist-info/licenses/THIRD_PARTY_NOTICES\.md",
    "py.typed": r"naturust/py\.typed",
    "_naturust.pyi": r"naturust/_naturust\.pyi",
    "the _naturust extension": r"naturust/_naturust\.[^/]*(so|pyd)",
}


def problems(whl: zipfile.ZipFile) -> list[str]:
    names = whl.namelist()
    found = [f"missing {what}" for what, pattern in REQUIRED.items()
             if not any(re.fullmatch(pattern, n) for n in names)]
    found += [f"installs the script {n}" for n in names if re.fullmatch(r"[^/]+\.data/scripts/.+", n)]
    for name in names:
        if re.fullmatch(r"[^/]+\.dist-info/entry_points\.txt", name):
            entry_points = configparser.ConfigParser()
            entry_points.read_string(whl.read(name).decode())
            for section in ("console_scripts", "gui_scripts"):
                if entry_points.has_section(section):
                    found += [f"installs the command {c}" for c in entry_points.options(section)]
    return found


def main(argv):
    if len(argv) < 2:
        print("usage: check_wheel.py WHEEL...", file=sys.stderr)
        return 2
    failed = False
    for path in argv[1:]:
        with zipfile.ZipFile(path) as whl:
            for problem in problems(whl):
                print(f"{path}: {problem}", file=sys.stderr)
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
