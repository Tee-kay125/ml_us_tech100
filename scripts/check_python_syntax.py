"""
Compile all project Python files to catch syntax errors.

Safe to run in WSL2.
This does not execute MT5 connection logic.
"""

from pathlib import Path
import py_compile


def main() -> None:
    python_files = sorted(
        list(Path("src").rglob("*.py")) +
        list(Path("scripts").rglob("*.py"))
    )

    failed = []

    for path in python_files:
        try:
            py_compile.compile(str(path), doraise=True)
            print(f"OK:      {path}")
        except Exception as exc:
            print(f"FAILED:  {path}")
            print(f"        {exc}")
            failed.append(path)

    print("\nSummary:")
    print(f"Checked: {len(python_files)}")
    print(f"Failed:  {len(failed)}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
