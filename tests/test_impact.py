import subprocess
from types import SimpleNamespace

import pytest

from src.kg.git_diff import diff_commits, parse_unified
from src.kg.impact import parse_description
REAL = {
    "Extract And Move Method": (
        "Extract And Move Method    private evaluate(elementNode PmdDocumentWrapper, properties PropertySource) : "
        "List<Item> extracted from public evaluate(root RootXmlNode, propertyValues PropertySource) : List<Node> in "
        "class net.sourceforge.pmd.lang.xml.rule.SaxonDomXPathQuery & moved to class "
        "net.sourceforge.pmd.lang.xml.rule.SaxonDomXPathQuery.XPathExpressionWithProperties",
        ("net.sourceforge.pmd.lang.xml.rule.SaxonDomXPathQuery",
         "net.sourceforge.pmd.lang.xml.rule.SaxonDomXPathQuery.XPathExpressionWithProperties", None, None)),
    "Extract Method": (
        "Extract Method     public assertEqualContent(b0 byte[], file Path) : void extracted from public "
        "assertEqualContent(b0 byte[], file File) : void in class org.apache.commons.io.test.TestUtils",
        ("org.apache.commons.io.test.TestUtils", "org.apache.commons.io.test.TestUtils", None, None)),
    "Inline Method": (
        "Inline Method      public withSingleBackend(backendName String, backendConfiguration BackendConfiguration) : "
        "DocumentationSetupHelper inlined to public withSingleBackend(backendConfiguration BackendConfiguration) : "
        "DocumentationSetupHelper in class org.hibernate.search.documentation.testsupport.DocumentationSetupHelper",
        ("org.hibernate.search.documentation.testsupport.DocumentationSetupHelper",
         "org.hibernate.search.documentation.testsupport.DocumentationSetupHelper", "withSingleBackend", None)),
    "Move And Inline Method": (
        "Move And Inline Method     public reportError(error ProcessingError) : void moved from class "
        "net.sourceforge.pmd.RuleContext to class net.sourceforge.pmd.processor.PmdRunnable & inlined to public run() : void",
        ("net.sourceforge.pmd.RuleContext", "net.sourceforge.pmd.processor.PmdRunnable", "run", None)),
    "Move Method": (
        "Move Method        public waitForCall() : void from class com.google.common.util.concurrent.FuturesTest."
        "SingleCallListener to public waitForCall() : void from class "
        "com.google.common.util.concurrent.JdkFutureAdaptersTest.SingleCallListener",
        ("com.google.common.util.concurrent.FuturesTest.SingleCallListener",
         "com.google.common.util.concurrent.JdkFutureAdaptersTest.SingleCallListener", None, "waitForCall")),
    "Move And Rename Method": (
        "Move And Rename Method     public forType(typeReference Class<T>) : BeanHolder<T> from class "
        "org.hibernate.search.engine.environment.bean.impl.ReflectionBeanProvider to public "
        "retrieveUsingConstructor(typeReference Class<T>) : BeanHolder<T> from class "
        "org.hibernate.search.engine.environment.bean.impl.BeanResolverImpl",
        ("org.hibernate.search.engine.environment.bean.impl.ReflectionBeanProvider",
         "org.hibernate.search.engine.environment.bean.impl.BeanResolverImpl", None, "retrieveUsingConstructor")),
}


@pytest.mark.parametrize("type_", sorted(REAL))
def test_parse_real_descriptions(type_):
    desc, want = REAL[type_]
    t = parse_description(type_, desc)
    assert (t.source_class, t.target_class, t.target_method, t.new_name) == want


def test_inline_into_package_private_method():
    t = parse_description("Move And Inline Method",
                          "Move And Inline Method x() : void moved from class a.A to class b.B & inlined to run() : void")
    assert (t.target_class, t.target_method) == ("b.B", "run")


def test_parse_unified_old_side():
    diff = """diff --git a/A.java b/A.java
--- a/A.java
+++ b/A.java
@@ -3,2 +3 @@ class A {
-    int x = foo(1);
-    int y = 2;
+    int x = Bar.foo(1);
@@ -10,0 +10,2 @@
+  added();
+  more();
diff --git a/Gone.java b/Gone.java
--- a/Gone.java
+++ /dev/null
@@ -1 +0,0 @@
-class Gone {}
"""
    a, gone = parse_unified(diff)
    assert a.old_path == "A.java" and a.removed == {3: "    int x = foo(1);", 4: "    int y = 2;"}
    assert a.old_ranges == [(3, 4), (10, 10)]
    assert gone.new_path is None and gone.removed == {1: "class Gone {}"}


def test_diff_commits_real_git(tmp_path):
    g = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True)
    g("init", "-q"); g("config", "user.email", "t@t"); g("config", "user.name", "t")
    (tmp_path / "A.java").write_text("class A {\n  void a() { foo(); }\n  void b() {}\n}\n")
    (tmp_path / "notes.txt").write_text("x")
    g("add", "."); g("commit", "-qm", "1")
    (tmp_path / "A.java").write_text("class A {\n  void a() { B.foo(); }\n  void b() {}\n}\n")
    (tmp_path / "notes.txt").write_text("y")
    g("commit", "-qam", "2")
    (d,) = diff_commits(tmp_path, "HEAD^", "HEAD")
    assert d.old_path == "A.java" and d.removed == {2: "  void a() { foo(); }"}