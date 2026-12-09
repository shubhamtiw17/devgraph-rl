from __future__ import annotations

import time
from collections import Counter

from src.data.swe_refactor import load
from src.kg.java_parser import parse_java

TARGET = 0.98


def main() -> None:
    items = load(include_excluded=True)
    t0 = time.time()
    miss_method, miss_class, syntax_err = [], [], 0
    by_type_total, by_type_miss = Counter(), Counter()
    n_methods = 0
    for i in items:
        jf = parse_java(i.sourceCodeBeforeForWhole, i.filePathBefore)
        n_methods += len(jf.methods)
        syntax_err += jf.has_errors
        by_type_total[i.type] += 1
        if i.methodNameBefore not in jf.method_ids():
            miss_method.append((i, jf))
            by_type_miss[i.type] += 1
        if i.classNameBefore not in jf.type_fqns():
            miss_class.append((i, jf))
    n = len(items)
    dt = time.time() - t0
    other_file = {"Move And Inline Method"}
    scored = [i for i in items if i.type not in other_file]
    m_miss = [x for x in miss_method if x[0].type not in other_file]
    c_miss = [x for x in miss_class if x[0].type not in other_file]
    m_rate = 1 - len(m_miss) / len(scored)
    c_rate = 1 - len(c_miss) / len(scored)
    print(f"files parsed: {n} in {dt:.1f}s ({1000 * dt / n:.1f} ms/file), methods found: {n_methods}")
    print(f"files with syntax errors: {syntax_err}")
    print(f"scored instances: {len(scored)} (excluded {n - len(scored)} Move And Inline: method is in another file)")
    print(f"refactored method found: {m_rate:.2%}   class found: {c_rate:.2%}   target: {TARGET:.0%}")
    print("\nmisses by refactoring type:")
    for t, tot in by_type_total.most_common():
        print(f"  {t:26s} {by_type_miss[t]:4d} / {tot}")
    for label, misses in (("method", m_miss), ("class", c_miss)):
        if misses:
            print(f"\nfirst {label} misses:")
            for i, jf in misses[:8]:
                want = i.methodNameBefore if label == "method" else i.classNameBefore
                near = sorted(x for x in (jf.method_ids() if label == "method" else jf.type_fqns())
                              if want.split("#")[-1].split(".")[-1] in x)[:3]
                print(f"  want {want}\n       closest parsed: {near or '-'}  (errors={jf.has_errors})")
    print("\nPASS" if min(m_rate, c_rate) >= TARGET else "\nBELOW TARGET")


if __name__ == "__main__":
    main()