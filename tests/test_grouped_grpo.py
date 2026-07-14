"""Standalone test for rLLM #605: Grouped GRPO configurable grouping key.

Tests:
1. _resolve_grouping_key produces correct group identifiers
2. _build_trajectory_groups respects grouping_key="task_id" (GROUPED_GRPO)
3. _build_trajectory_groups respects grouping_key="task_id:name" (default GRPO)
4. GROUPED_GRPO estimator produces same math as GRPO
5. TransformConfig.grouping_key default preserves current behavior
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np


# ── Test 1: _resolve_grouping_key ──
def test_resolve_grouping_key():
    """Test that _resolve_grouping_key produces correct group identifiers."""

    # Mock Episode and Trajectory
    class MockEpisode:
        def __init__(self, task_id, rollout_idx):
            self.task_id = task_id
            self.rollout_idx = rollout_idx
            self.termination_reason = None
            self.is_correct = None

    class MockTrajectory:
        def __init__(self, name):
            self.name = name
            self.steps = [type('Step', (), {'reward': 1.0})()]

    ep = MockEpisode(task_id="math_problem_1", rollout_idx=0)
    traj = MockTrajectory(name="solver")

    # Default grouping_key: "task_id:name"
    key_default = _resolve_grouping_key(ep, traj, "task_id:name")
    assert key_default == "math_problem_1:solver", f"Expected 'math_problem_1:solver', got '{key_default}'"

    # GROUPED_GRPO grouping_key: "task_id"
    key_task = _resolve_grouping_key(ep, traj, "task_id")
    assert key_task == "math_problem_1", f"Expected 'math_problem_1', got '{key_task}'"

    # Just name: "name"
    key_name = _resolve_grouping_key(ep, traj, "name")
    assert key_name == "solver", f"Expected 'solver', got '{key_name}'"

    # Custom: "task_id:rollout_idx"
    key_custom = _resolve_grouping_key(ep, traj, "task_id:rollout_idx")
    assert key_custom == "math_problem_1:0", f"Expected 'math_problem_1:0', got '{key_custom}'"

    print("[PASS] Test 1: _resolve_grouping_key produces correct group identifiers")


# ── Test 2: grouping_key="task_id" groups all trajectories per task together ──
def test_grouping_by_task_id():
    """With grouping_key='task_id', all trajectories for a task share one group."""

    class MockEpisode:
        def __init__(self, task_id, rollout_idx, trajectories):
            self.task_id = task_id
            self.rollout_idx = rollout_idx
            self.trajectories = trajectories
            self.termination_reason = None
            self.is_correct = None

    class MockTrajectory:
        def __init__(self, name):
            self.name = name
            self.steps = [type('Step', (), {'reward': 1.0})()]

    # One task with 3 trajectories (solver, judge, default)
    trajectories = [MockTrajectory("solver"), MockTrajectory("judge"), MockTrajectory("default")]
    episodes = [MockEpisode("task_1", 0, trajectories)]

    config = TransformConfig(grouping_key="task_id")
    groups = _build_trajectory_groups(episodes, config)

    # Should be ONE group for task_1 (all 3 trajectories)
    assert len(groups) == 1, f"Expected 1 group, got {len(groups)}"
    assert len(groups[0].trajectories) == 3, f"Expected 3 trajectories, got {len(groups[0].trajectories)}"
    assert groups[0].group_id == "task_1", f"Expected group_id='task_1', got '{groups[0].group_id}'"

    print("[PASS] Test 2: grouping_key='task_id' groups all trajectories per task together")


# ── Test 3: grouping_key="task_id:name" (default) splits by trajectory name ──
def test_grouping_by_task_id_name():
    """With grouping_key='task_id:name' (default), each name gets a separate group."""

    class MockEpisode:
        def __init__(self, task_id, rollout_idx, trajectories):
            self.task_id = task_id
            self.rollout_idx = rollout_idx
            self.trajectories = trajectories
            self.termination_reason = None
            self.is_correct = None

    class MockTrajectory:
        def __init__(self, name):
            self.name = name
            self.steps = [type('Step', (), {'reward': 1.0})()]

    # One task with 3 trajectories (solver, judge, default)
    trajectories = [MockTrajectory("solver"), MockTrajectory("judge"), MockTrajectory("default")]
    episodes = [MockEpisode("task_1", 0, trajectories)]

    config = TransformConfig(grouping_key="task_id:name")  # default
    groups = _build_trajectory_groups(episodes, config)

    # Should be 3 groups (one per trajectory name)
    assert len(groups) == 3, f"Expected 3 groups, got {len(groups)}"
    group_ids = [g.group_id for g in groups]
    assert "task_1:solver" in group_ids, f"Expected 'task_1:solver' in {group_ids}"
    assert "task_1:judge" in group_ids, f"Expected 'task_1:judge' in {group_ids}"
    assert "task_1:default" in group_ids, f"Expected 'task_1:default' in {group_ids}"

    print("[PASS] Test 3: grouping_key='task_id:name' splits by trajectory name")


# ── Test 4: GROUPED_GRPO estimator math ──
def test_grouped_grpo_estimator_math():
    """GROUPED_GRPO produces identical advantage values as GRPO for the same input groups."""

    rewards = [np.array([1.0, 0.5, 0.0]), np.array([0.8, 0.3, 0.1])]

    # GRPO advantages
    algo_config = AlgorithmConfig(estimator=rLLMAdvantageEstimator.GRPO, norm_adv_by_std_in_grpo=True)
    grpo_adv, grpo_ret = calculate_grpo_advantages(rewards, algo_config)

    # GROUPED_GRPO advantages
    algo_config_gg = AlgorithmConfig(estimator=rLLMAdvantageEstimator.GROUPED_GRPO, norm_adv_by_std_in_grpo=True)
    gg_adv, gg_ret = calculate_grouped_grpo_advantages(rewards, algo_config_gg)

    for i in range(len(rewards)):
        assert np.allclose(grpo_adv[i], gg_adv[i], atol=1e-8), \
            f"GRPO and GROUPED_GRPO advantages differ at group {i}"
        assert np.allclose(grpo_ret[i], gg_ret[i], atol=1e-8), \
            f"GRPO and GROUPED_GRPO returns differ at group {i}"

    print("[PASS] Test 4: GROUPED_GRPO estimator math identical to GRPO")


# ── Test 5: TransformConfig.grouping_key default ──
def test_transform_config_default():
    """TransformConfig default grouping_key='task_id:name' preserves current behavior."""

    config = TransformConfig()
    assert config.grouping_key == "task_id:name", \
        f"Expected default grouping_key='task_id:name', got '{config.grouping_key}'"

    # Explicit override
    config_custom = TransformConfig(grouping_key="task_id")
    assert config_custom.grouping_key == "task_id", \
        f"Expected grouping_key='task_id', got '{config_custom.grouping_key}'"

    print("[PASS] Test 5: TransformConfig.grouping_key default preserves current behavior")


# ── Run all tests ──
if __name__ == "__main__":
    from rllm.trainer.algorithms.config import TransformConfig, AlgorithmConfig, rLLMAdvantageEstimator
    from rllm.trainer.algorithms.transform import _resolve_grouping_key, _build_trajectory_groups
    from rllm.trainer.algorithms.advantage import calculate_grpo_advantages, calculate_grouped_grpo_advantages

    test_resolve_grouping_key()
    test_grouping_by_task_id()
    test_grouping_by_task_id_name()
    test_grouped_grpo_estimator_math()
    test_transform_config_default()

    print("\n=== ALL 5 TESTS PASSED ===")
