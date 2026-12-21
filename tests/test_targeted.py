from pathlib import Path

from src.harness.junit_xml import parse_reports
from src.harness.targeted import build_tool, clear_reports, command_for, module_of
from src.kg.test_select import Selection, SelectedTest


def _touch(root: Path, *rels: str) -> None:
    for r in rels:
        p = root / r
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")


def _sel(*tests):
    return Selection([SelectedTest(c, m, f, d, "graph") for c, m, f, d in tests])


def test_maven_multimodule_command(tmp_path):
    _touch(tmp_path, "pom.xml", "core/pom.xml", "core/src/test/java/a/FooTest.java",
           "io/pom.xml", "io/src/test/java/b/BarTest.java")
    (tmp_path / "pom.xml").write_text("<project><modules><module>core</module><module>io</module></modules></project>")
    assert build_tool(tmp_path) == "maven"
    assert module_of(tmp_path, "core/src/test/java/a/FooTest.java", "maven") == "core"
    sel = _sel(("a.FooTest", "one", "core/src/test/java/a/FooTest.java", 1),
               ("a.FooTest", "two", "core/src/test/java/a/FooTest.java", 2),
               ("b.BarTest", "x", "io/src/test/java/b/BarTest.java", 3))
    cmd, modules = command_for(tmp_path, sel, "commons-io")
    assert modules == ["core", "io"]
    assert cmd.startswith("mvn -B -q -pl core,io -am test -Dtest='BarTest#x,FooTest#one+two'")
    assert "-Dcheckstyle.skip=true" in cmd and "-Dmaven.test.failure.ignore=true" in cmd


def test_maven_single_module_has_no_pl(tmp_path):
    _touch(tmp_path, "pom.xml", "src/test/java/a/FooTest.java")
    cmd, modules = command_for(tmp_path, _sel(("a.FooTest", "t", "src/test/java/a/FooTest.java", 1)), "gson")
    assert modules == [""] and cmd.startswith("mvn -B -q test -Dtest='FooTest#t'")


def test_gradle_command_and_project_extra(tmp_path):
    _touch(tmp_path, "gradlew", "build.gradle.kts", "jupiter-tests/build.gradle.kts",
           "jupiter-tests/src/test/java/a/XTest.java")
    sel = _sel(("a.XTest", "works", "jupiter-tests/src/test/java/a/XTest.java", 1))
    cmd, modules = command_for(tmp_path, sel, "junit5")
    assert modules == ["jupiter-tests"]
    assert cmd.startswith("./gradlew -p jupiter-tests test --tests 'a.XTest.works' --no-build-cache")
    assert "--continue" in cmd and "/harness/targeted-skips.gradle" in cmd and "-x " not in cmd


def test_reports_cleared_and_passed_ids(tmp_path):
    rep = tmp_path / "m/target/surefire-reports"
    rep.mkdir(parents=True)
    (rep / "TEST-a.xml").write_text('<testsuite><testcase classname="a.T" name="ok"/>'
                                    '<testcase classname="a.T" name="bad"><failure/></testcase></testsuite>')
    o = parse_reports(tmp_path, with_passed=True)
    assert o.passed_ids == {"a.T#ok"} and o.failed == {"a.T#bad"}
    clear_reports(tmp_path)
    assert parse_reports(tmp_path).total == 0


def test_maven_separate_reactor_like_guava_android(tmp_path):
    _touch(tmp_path, "android/guava-tests/pom.xml", "android/guava-tests/test/a/FooTest.java")
    (tmp_path / "pom.xml").write_text("<project><modules><module>guava</module></modules></project>")
    (tmp_path / "android/pom.xml").write_text("<project><modules><module>guava-tests</module></modules></project>")
    from src.harness.targeted import maven_reactor
    assert maven_reactor(tmp_path, "android/guava-tests") == ("android", "guava-tests")
    cmd, _ = command_for(tmp_path, _sel(("a.FooTest", "t", "android/guava-tests/test/a/FooTest.java", 1)), "guava")
    assert cmd.startswith("mvn -B -q -f android/pom.xml -pl guava-tests -am test -Dtest='FooTest#t'")


def test_compile_only_fallback(tmp_path):
    _touch(tmp_path, "pom.xml", "core/pom.xml", "core/src/main/java/a/A.java")
    (tmp_path / "pom.xml").write_text("<project><modules><module>core</module></modules></project>")
    cmd, modules = command_for(tmp_path, Selection(), "shiro", compile_only=True,
                               files=["core/src/main/java/a/A.java"])
    assert modules == ["core"] and cmd.startswith("mvn -B -q -pl core -am test-compile")
    _touch(tmp_path / "g", "gradlew", "lib/build.gradle", "lib/src/main/java/A.java")
    gcmd, _ = command_for(tmp_path / "g", Selection(), "x", compile_only=True, files=["lib/src/main/java/A.java"])
    assert gcmd.startswith("./gradlew -p lib testClasses --no-build-cache")