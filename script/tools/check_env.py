# -*- coding: utf-8 -*-
"""Environment self-check for PlanningSystem22.

Run by double-clicking ``check_env.bat`` in the project root, or:

    runtime\\python.exe script\\tools\\check_env.py

Writes ``result/env_report.txt`` (UTF-8) and prints the same text.

What it checks
--------------
1. Which interpreter is running (must be the bundled Python 3.9 in runtime/).
2. sys.path and environment variables that could pull in foreign packages.
3. Every third-party package: version, where it was imported from, and whether
   that location is inside this project.  Compared with the versions the
   project was bundled with.
4. Compiled extension tags in site-packages (must all be cp39 / abi-neutral).
5. Leftover __pycache__ files written by other Python versions.
6. Runs the synthetic test-suite (tests.run_tests) with this interpreter.

It never modifies anything except writing the report file.
"""

from __future__ import print_function

import datetime
import importlib
import io
import os
import platform
import re
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SCRIPT = os.path.join(ROOT, "script")
SITE = os.path.join(ROOT, "site-packages")
RUNTIME = os.path.join(ROOT, "runtime")

# Versions found in site-packages on 2026-11-13.  "prefix" entries only need
# to start with the given string.
EXPECTED = [
    # import name, expected version (prefix), how to read the version
    ("numpy", "1.23.0", lambda m: m.__version__),
    ("numba", "0.56.4", lambda m: m.__version__),
    ("llvmlite", "0.39.1", lambda m: m.__version__),
    ("SimpleITK", "2.1.1", lambda m: m.__version__),
    ("vtk", "9.2", lambda m: m.vtkVersion.GetVTKVersion()),
    ("pyvista", "0.42.3", lambda m: m.__version__),
    ("pyvistaqt", "0.11.0", lambda m: m.__version__),
    ("matplotlib", "3.5.3", lambda m: m.__version__),
    ("pydicom", "2.3.0", lambda m: m.__version__),
    ("gmsh", "4.15", lambda m: getattr(m, "__version__", "?")),
    ("scooby", "0.5.12", lambda m: m.__version__),
    ("PyQt5.QtCore", None, lambda m: "PyQt %s / Qt %s" % (m.PYQT_VERSION_STR, m.QT_VERSION_STR)),
    ("qtpy", None, lambda m: m.__version__),
    ("qdarktheme", None, lambda m: getattr(m, "__version__", "?")),
    ("qtawesome", None, lambda m: getattr(m, "__version__", "?")),
    ("PIL", None, lambda m: m.__version__),
    ("PySimpleGUI", None, lambda m: getattr(m, "version", getattr(m, "__version__", "?"))),
    ("packaging", None, lambda m: getattr(m, "__version__", "?")),
    ("dateutil", None, lambda m: getattr(m, "__version__", "?")),
    ("kiwisolver", None, lambda m: getattr(m, "__version__", "?")),
    ("pyparsing", None, lambda m: getattr(m, "__version__", "?")),
]

LINES = []
PROBLEMS = []


def out(text=""):
    LINES.append(text)
    try:
        print(text)
    except Exception:  # console code page cannot show the text
        print(text.encode("ascii", "replace").decode("ascii"))


def problem(text):
    PROBLEMS.append(text)
    out("  [PROBLEM] " + text)


def inside(path, folder):
    try:
        a = os.path.normcase(os.path.abspath(path))
        b = os.path.normcase(os.path.abspath(folder))
        return a == b or a.startswith(b + os.sep)
    except Exception:
        return False


def section(title):
    out()
    out("=" * 70)
    out(title)
    out("=" * 70)


def check_interpreter():
    section("1. Interpreter")
    out("time            : %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    out("project root    : %s" % ROOT)
    out("sys.executable  : %s" % sys.executable)
    out("sys.version     : %s" % sys.version.replace("\n", " "))
    out("platform        : %s" % platform.platform())
    out("isolated flag   : %s   no_site flag: %s" % (sys.flags.isolated, sys.flags.no_site))
    if sys.version_info[:2] != (3, 9):
        problem("Python %d.%d is running; the bundled packages are built for Python 3.9 only."
                % sys.version_info[:2])
    if not inside(sys.executable, RUNTIME):
        problem("Interpreter is not the bundled one in runtime/. Use start.bat / py39.bat.")
    pth = os.path.join(RUNTIME, "python39._pth")
    if os.path.exists(pth):
        with io.open(pth, encoding="utf-8", errors="replace") as f:
            entries = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]
        out("python39._pth   : %s" % entries)
        want = [os.path.normcase(os.path.abspath(p)) for p in (SITE, SCRIPT)]
        have = [os.path.normcase(os.path.abspath(os.path.join(RUNTIME, e))) for e in entries]
        for w in want:
            if w not in have:
                problem("python39._pth does not list %s (bundled interpreter ignores PYTHONPATH)." % w)
    else:
        out("python39._pth   : (missing)")


def check_paths():
    section("2. sys.path and environment")
    for i, p in enumerate(sys.path):
        tag = ""
        if p and not inside(p, ROOT):
            tag = "   <-- outside the project"
        out("  [%d] %s%s" % (i, p, tag))
    foreign = [p for p in sys.path if p and not inside(p, ROOT)]
    if foreign:
        problem("sys.path contains folders outside the project: packages may be mixed.")
    for var in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "CONDA_PREFIX", "VIRTUAL_ENV"):
        out("  %-15s = %s" % (var, os.environ.get(var, "")))
    for need in (SITE, SCRIPT):
        if not any(os.path.normcase(os.path.abspath(p or ".")) == os.path.normcase(need)
                   for p in sys.path):
            problem("%s is not on sys.path." % need)


def check_packages():
    section("3. Packages (version / location)")
    for name, expected, getter in EXPECTED:
        try:
            mod = importlib.import_module(name)
        except Exception as exc:
            problem("cannot import %s: %s: %s" % (name, type(exc).__name__, exc))
            continue
        try:
            version = str(getter(mod))
        except Exception as exc:
            version = "? (%s)" % exc
        location = getattr(mod, "__file__", "") or ""
        where = "project" if inside(location, ROOT) else "OUTSIDE PROJECT"
        note = ""
        if expected is not None and not version.startswith(expected):
            note = "   expected %s*" % expected
        out("  %-13s %-28s %s%s" % (name, version, where, note))
        if where != "project":
            problem("%s was imported from %s" % (name, location))
        if note:
            problem("%s version is %s, expected %s*" % (name, version, expected))
    # relationships that matter
    try:
        import numba
        import numpy
        nv = tuple(int(x) for x in numpy.__version__.split(".")[:2])
        if numba.__version__.startswith("0.56") and nv > (1, 23):
            problem("numba 0.56 needs numpy <= 1.23 but numpy is %s" % numpy.__version__)
    except Exception:
        pass


def check_binary_tags():
    section("4. Compiled extension tags in site-packages")
    counts = {}
    wrong = []
    for base, dirs, files in os.walk(SITE):
        for fn in files:
            if not fn.lower().endswith(".pyd"):
                continue
            m = re.search(r"\.(cp\d+)-win_amd64\.pyd$", fn)
            tag = m.group(1) if m else "untagged"
            counts[tag] = counts.get(tag, 0) + 1
            if m and tag != "cp39":
                wrong.append(os.path.join(base, fn))
    out("  " + (", ".join("%s: %d" % kv for kv in sorted(counts.items())) or "(no .pyd found)"))
    for w in wrong[:20]:
        problem("extension built for another Python version: %s" % os.path.relpath(w, ROOT))


def check_pycache():
    section("5. __pycache__ written by other Python versions")
    counts = {}
    for top in (SCRIPT, SITE):
        for base, dirs, files in os.walk(top):
            if os.path.basename(base) != "__pycache__":
                continue
            for fn in files:
                m = re.search(r"\.cpython-(\d+)(?:\.opt-\d)?\.pyc$", fn)
                if m:
                    key = (os.path.basename(top), m.group(1))
                    counts[key] = counts.get(key, 0) + 1
    for (top, ver), n in sorted(counts.items()):
        mark = "" if ver == "39" else "   <-- this folder was once run with Python %s.%s" % (ver[0], ver[1:])
        out("  %-13s cpython-%s: %d files%s" % (top, ver, n, mark))
    out("  (These files are harmless leftovers; they only show which interpreters were used.)")


def run_tests():
    section("6. Synthetic test-suite (tests.run_tests)")
    if not os.path.isdir(os.path.join(SCRIPT, "tests")):
        out("  tests/ not found - skipped")
        return
    try:
        proc = subprocess.Popen([sys.executable, "-m", "tests.run_tests"], cwd=SCRIPT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        raw, _ = proc.communicate()
        text = raw.decode("utf-8", "replace")
    except Exception:
        problem("could not start the test-suite")
        out(traceback.format_exc())
        return
    for line in text.splitlines():
        out("  | " + line.rstrip())
    if proc.returncode != 0:
        problem("test-suite exit code %s" % proc.returncode)


def main():
    steps = (check_interpreter, check_paths, check_packages, check_binary_tags,
             check_pycache, run_tests)
    for fn in steps:
        try:
            fn()
        except Exception:
            problem("%s crashed" % fn.__name__)
            out(traceback.format_exc())
    section("SUMMARY")
    if PROBLEMS:
        out("%d problem(s):" % len(PROBLEMS))
        for p in PROBLEMS:
            out("  - " + p)
    else:
        out("OK - interpreter, packages and tests are consistent.")
    report_dir = os.path.join(ROOT, "result")
    try:
        if not os.path.isdir(report_dir):
            os.makedirs(report_dir)
        path = os.path.join(report_dir, "env_report.txt")
        with io.open(path, "w", encoding="utf-8") as f:
            f.write(u"\n".join(LINES) + u"\n")
        print("\nreport written to %s" % path)
    except Exception:
        print("could not write the report file")
        traceback.print_exc()
    return 1 if PROBLEMS else 0


if __name__ == "__main__":
    sys.exit(main())
