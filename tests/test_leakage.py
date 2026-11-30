"""The leakage checker must fail on every kind of leak it is meant to catch."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from splits import LeakageError, check_leakage  # noqa: E402


def df(ids, session="ses-M000"):
    return pd.DataFrame({"ptid": ids, "session": [session] * len(ids)})


def expect_fail(fn, what):
    try:
        fn()
    except LeakageError:
        print(f"  caught: {what}")
        return
    raise AssertionError(f"leakage NOT caught: {what}")


check_leakage(df(["a", "b"]), df(["c"]), df(["d"]), pretrain=df(["x"]))
expect_fail(lambda: check_leakage(df(["a", "b"]), df(["b"]), df(["d"])), "train/val overlap")
expect_fail(lambda: check_leakage(df(["a"]), df(["c"]), df(["a"])), "train/test overlap")
expect_fail(lambda: check_leakage(df(["a", "a"]), df(["c"]), df(["d"])), "repeated subject")
expect_fail(lambda: check_leakage(df(["a"]), df(["c"], "ses-M012"), df(["d"])), "non-baseline session")
expect_fail(lambda: check_leakage(df(["a"]), df(["c"]), df(["d"]), pretrain=df(["d"])), "test subject in pre-training")
expect_fail(lambda: check_leakage(df(["a"]), df(["c"]), df(["d"]), external=df(["a"])), "external overlaps train")
print("leakage tests passed")
