"""Shared test setup."""

import os


def pytest_configure(config):
    """Bind the default robot config to a real task when a suite is available.

    `conf/robot/*.yaml` takes its robot package from LEANRETARGET_H2R_TASK. Real packages are not
    part of this repository; with LEANRETARGET_H2R_SUITE set, the first two-hand task of that
    suite is used. Without either variable, checks that need a real robot fail or skip.
    """
    suite = os.environ.get("LEANRETARGET_H2R_SUITE")
    if suite and "LEANRETARGET_H2R_TASK" not in os.environ:
        import h2r_io

        for case in h2r_io.load_suite(suite).cases:
            if set(case.hand_sides) == {"left", "right"}:
                os.environ["LEANRETARGET_H2R_TASK"] = str(case.task)
                break
