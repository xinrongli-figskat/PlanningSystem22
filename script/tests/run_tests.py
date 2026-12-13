"""Run all tests without pytest (the bundled runtime may not have it).

    cd script
    ..\\runtime\\python.exe -m tests.run_tests

Every ``test_*`` function in tests/test_*.py is executed; pytest also works
(`python -m pytest tests`) where available.
"""

import importlib
import pathlib
import sys
import time
import traceback


def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    root = here.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    failed = 0
    total = 0
    for f in sorted(here.glob("test_*.py")):
        mod = importlib.import_module("tests." + f.stem)
        for name in sorted(dir(mod)):
            if not name.startswith("test_"):
                continue
            total += 1
            t0 = time.perf_counter()
            try:
                getattr(mod, name)()
                print("PASS  %-55s %6.2fs" % (f.stem + "." + name, time.perf_counter() - t0))
            except Exception:
                failed += 1
                print("FAIL  %s.%s" % (f.stem, name))
                traceback.print_exc()
    print("\n%d passed, %d failed" % (total - failed, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
