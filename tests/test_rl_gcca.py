from src.rl.gcca import block_advantages, block_spans, credits, without

A = "<<<<<<< SEARCH A.java\nold1\n=======\nnew1\n>>>>>>> REPLACE"
B = "<<<<<<< SEARCH A.java\nold2\n=======\nnew2\n>>>>>>> REPLACE"
TEXT = A + "\n\n" + B


def test_spans_and_without():
    spans = block_spans(TEXT)
    assert len(spans) == 2
    assert "new1" not in without(TEXT, spans, 0) and "new2" in without(TEXT, spans, 0)


def test_credit_is_reward_drop():
    # verifier stand-in: block A is worth 0.1, block B is harmful (-0.05)
    def score(t):
        return (0.1 if "new1" in t else 0.0) + (-0.05 if "new2" in t else 0.0)
    spans, cs = credits(TEXT, score(TEXT), score)
    assert [round(c, 3) for c in cs] == [0.1, -0.05]


def test_single_block_gets_no_credit_and_scale_floor():
    _, cs = credits(A, 0.2, lambda t: 0.0)
    assert cs == [0.0]
    adv = block_advantages([0.04, -0.04], group_sd=0.0)          # uniform group: floor 0.05
    assert round(adv[0], 3) == 0.4 and round(adv[1], 3) == -0.4


def test_token_advantages_follow_block_spans():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("grpo_step", pathlib.Path("scripts/grpo_step.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    offsets = [(0, 3), (3, 8), (10, 14), (20, 25)]
    out = m.token_advantages(offsets, 0.5, [(0, 9), (18, 30)], [0.2, -0.4])
    assert [round(x, 6) for x in out] == [0.7, 0.7, 0.5, 0.1]
    assert m.token_advantages(offsets, 0.5, None, None) == [0.5] * 4
