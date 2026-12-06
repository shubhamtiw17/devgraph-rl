from src.harness.junit_xml import parse_reports

XML = """<testsuite name="s"><testcase classname="a.B" name="ok"/>
<testcase classname="a.B" name="bad"><failure message="x"/></testcase>
<testcase classname="a.C" name="err"><error/></testcase>
<testcase classname="a.C" name="skip"><skipped/></testcase></testsuite>"""


def test_parse_maven_and_gradle(tmp_path):
    (tmp_path / "m/target/surefire-reports").mkdir(parents=True)
    (tmp_path / "m/target/surefire-reports/TEST-a.xml").write_text(XML)
    (tmp_path / "g/build/test-results/test").mkdir(parents=True)
    (tmp_path / "g/build/test-results/test/TEST-b.xml").write_text(
        '<testsuite><testcase classname="g.D" name="ok"/></testsuite>')
    (tmp_path / "h/target/test-results/test").mkdir(parents=True)        # hibernate-orm layout
    (tmp_path / "h/target/test-results/test/TEST-c.xml").write_text(
        '<testsuite><testcase classname="h.E" name="ok"/></testsuite>')
    (tmp_path / "broken/target/surefire-reports").mkdir(parents=True)
    (tmp_path / "broken/target/surefire-reports/TEST-x.xml").write_text("<oops")
    o = parse_reports(tmp_path)
    assert o.total == 6 and o.skipped == 1 and o.passed == 3
    assert o.failed == {"a.B#bad", "a.C#err"}
