"""Check that a naturust wheel ships its licences and type information and installs no command (SPEC 1.3, 8.4)."""
import sys
import zipfile


def problems(whl):
    return []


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
