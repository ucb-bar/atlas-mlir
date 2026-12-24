"""Required compiler suites must execute even when run outside CTest."""
from pathlib import Path

import pytest


def pytest_sessionstart(session):
    session.config.pluginmanager.register(RequiredSuites())


class RequiredSuites:
    def __init__(self):
        self.skipped = []

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            path = Path(report.nodeid.split("::")[0])
            if (path.parts[:1] == ("tests",) or path.parts[:2] == ("adapter", "tests")
                    or path.name in {"test_check_python_imports.py", "test_deployment.py",
                                     "test_penguin_reference.py", "test_penguin_json_adapter.py",
                                     "test_slot_scheduling.py"}):
                self.skipped.append(report.nodeid)

    pytest_collectreport = pytest_runtest_logreport

    def pytest_sessionfinish(self, session, exitstatus):
        if self.skipped and exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        for name in self.skipped:
            terminalreporter.write_line(f"Required test skipped: {name}", red=True)
