"""Week 4: reward shaping in src/rl/score.py."""

def test_reward_full_pass_dominates():
    from src.rl.score import reward_of
    goals = [("a", True)] * 4 + [("b", False)]
    assert reward_of("subgoal", True, goals) == 1.0
    assert 0 < reward_of("subgoal", False, goals) <= 0.2
    assert reward_of("binary", False, goals) == 0.0
