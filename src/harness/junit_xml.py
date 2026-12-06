"""Read JUnit XML reports (Maven surefire/failsafe, Gradle) into per-test outcomes."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

# Gradle writes to <buildDir>/test-results; some projects (hibernate-orm) set buildDir=target.
REPORT_GLOBS = ("**/surefire-reports/TEST-*.xml", "**/failsafe-reports/TEST-*.xml",
                "**/test-results/**/TEST-*.xml")


@dataclass
class TestOutcome:
    total: int = 0
    skipped: int = 0
    failed: set[str] = field(default_factory=set)     # "Class#method"

    @property
    def passed(self) -> int:
        return self.total - self.skipped - len(self.failed)


def parse_reports(root: Path) -> TestOutcome:
    out, seen = TestOutcome(), set()
    for pattern in REPORT_GLOBS:
        for f in root.glob(pattern):
            if f in seen:
                continue
            seen.add(f)
            try:
                tree = ET.parse(f)
            except ET.ParseError:
                continue
            for tc in tree.iter("testcase"):
                tid = f"{tc.get('classname', '')}#{tc.get('name', '')}"
                out.total += 1
                if tc.find("skipped") is not None:
                    out.skipped += 1
                elif tc.find("failure") is not None or tc.find("error") is not None:
                    out.failed.add(tid)
    return out
