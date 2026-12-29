#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal output localisation for the AI-Infra calculator toolkit.

Design notes
------------
Every tool keeps its Chinese source strings. Each Chinese string literal is
wrapped in ``T(...)``; at run time ``T`` either returns the original (LANG
== "zh", the default) or looks the string up in ``i18n_en.json``.

Two consequences worth knowing:

* A missing translation degrades to the Chinese original rather than to a
  crash or a placeholder, so a partially translated table is still usable.
* Because format templates are translated *before* ``%`` is applied, the
  English template must keep the same conversion specifiers, in the same
  order, as the Chinese one. ``selftest()`` below checks exactly that.

``--lang`` is stripped from ``sys.argv`` before argparse runs, which keeps
this working identically for the flat tools and for the ones that use
subcommands, with no change to their parser definitions.
"""

import json
import atexit
import os
import re
import sys

LANG = "zh"
_TABLE = None

_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "i18n_en.json")
# %-style specifiers, e.g. %s %.2f %-18s %8.1f %%
_SPEC = re.compile(r"%[-+ #0]*[\d*]*(?:\.\d+)?[hlL]?[diouxXeEfgGcrsa%]")


def _types(s):
    """Conversion letters only: width changes between languages are expected,
    a different conversion (or a different count) is a bug."""
    return [m.group(0)[-1] for m in _SPEC.finditer(s)]


def _table():
    global _TABLE
    if _TABLE is None:
        try:
            with open(_TABLE_PATH, encoding="utf-8") as fh:
                _TABLE = json.load(fh)
        except (IOError, OSError, ValueError):
            _TABLE = {}
    return _TABLE


MISSES = []


def T(s):
    """Translate one source string for the active language."""
    if LANG == "zh":
        return s
    t = _table()
    if s not in t and os.environ.get("I18N_REPORT_MISSES"):
        MISSES.append(s)
    return t.get(s, s)


def init_from_argv(argv=None):
    """Consume --lang/-lang=xx from argv so argparse never sees it."""
    global LANG
    argv = sys.argv if argv is None else argv
    out = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--lang" and i + 1 < len(argv):
            LANG = argv[i + 1]
            i += 2
            continue
        if a.startswith("--lang="):
            LANG = a.split("=", 1)[1]
            i += 1
            continue
        out.append(a)
        i += 1
    argv[:] = out
    if LANG not in ("zh", "en"):
        sys.stderr.write("i18n: unknown --lang %r, falling back to zh\n" % LANG)
        LANG = "zh"
    return LANG


def selftest(verbose=True):
    """Check the table: same conversions in order, no leftover Chinese.

    Run with:  python3 i18n.py
    """
    tbl = _table()
    bad_spec, untranslated, empty = [], [], []
    for zh, en in sorted(tbl.items()):
        if not en:
            empty.append(zh)
            continue
        if _types(zh) != _types(en):
            bad_spec.append((zh, en))
        if re.search(r"[\u4e00-\u9fff]", en):
            untranslated.append((zh, en))
    if verbose:
        print("entries            : %d" % len(tbl))
        print("format mismatch    : %d" % len(bad_spec))
        for zh, en in bad_spec:
            print("   zh %r" % zh)
            print("   en %r" % en)
        print("empty translation  : %d" % len(empty))
        for zh in empty:
            print("   %r" % zh)
        print("Chinese left in en : %d" % len(untranslated))
        for zh, en in untranslated:
            print("   %r" % en)
    return not (bad_spec or untranslated or empty)


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)


@atexit.register
def _report_misses():
    if MISSES:
        import sys
        sys.stderr.write("MISSING %d\n" % len(MISSES))
        for m in dict.fromkeys(MISSES):
            sys.stderr.write("KEY<<<%s>>>\n" % m)
