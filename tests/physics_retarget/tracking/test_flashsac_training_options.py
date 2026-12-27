"""FlashSAC training options: early stopping, replay sampling and saved configurations."""

from dataclasses import replace

import pytest

from tests.fixtures.rl_tracking_config import resolved_options


def training_config(*overrides):
    return resolved_options("stage/rl_train/simulator=mujoco", *overrides)["training"]


def _rule(**fields):
    return tuple(f"rl_train.early_stopping.{name}={value}" for name, value in fields.items())


# The rules the histories below are written for, independent of the current defaults.
FIRST_HIT = _rule(
    window=1, max_auc_gain_pp=1.0, min_iterations=0, qualify="current", consecutive=2,
    required_success_rate=0.95,
)
PLATEAU = ("stage/rl_train/early_stopping=plateau", *_rule(
    window=5, max_auc_gain_pp=0.5, min_iterations=10000, qualify="any", consecutive=1,
    required_success_rate=0.95,
))


def test_first_hit_selects_the_best_checkpoint_of_two_qualified_validations():
    from leanretarget.physics_retarget.tracking.training.early_stopping import Candidate, Selection
    from leanretarget.physics_retarget.tracking.training.flashsac import validate_training

    training = training_config(
        *FIRST_HIT, "rl_train.early_stopping.start_iteration=1000",
        "rl_train.early_stopping.interval=1000",
    )
    stopping = validate_training(training)
    assert stopping.iterations(3500) == {1000, 2000, 3000, 3500}
    # h2r-bench conf/evaluation/evaluate.yaml, disturbance.
    assert stopping.disturbance == {
        "linear_acceleration_std_m_s2": 0.1, "angular_acceleration_std_rad_s2": 0.3,
    }
    selection = Selection(stopping)
    assert selection.observe(Candidate(1000, "a", 90, 1.0)) is None
    selection.observe(Candidate(2000, "b", 92, 1.0))
    selection.observe(Candidate(3000, "c", 92, 0.9))
    assert selection.delivered is None
    assert selection.summary(3000)["selected_iteration"] == 2000
    assert selection.observe(Candidate(3500, "d", 93, 1.0)) == 1
    assert selection.delivered is None  # Two validations in a row must meet the criterion.
    selection.observe(Candidate(4000, "e", 92.5, 1.0))
    assert selection.delivered.iteration == 3500
    assert selection.summary(4000)["selection_reason"] == "early_stopping"
    training["early_stopping"]["enabled"] = False
    assert validate_training(training) is None


def test_plateau_stops_on_the_gain_over_a_window_and_replays_like_training():
    from leanretarget.physics_retarget.tracking.training.early_stopping import Candidate, Selection
    from leanretarget.physics_retarget.tracking.training.flashsac import validate_training

    first_hit = validate_training(training_config(*FIRST_HIT))
    plateau = validate_training(training_config(*PLATEAU))

    # A slow steady rise never gains 1 point per validation, yet 5 of them gain over 0.5.
    aucs = [80, 88, 88.5, *(89 + 0.2 * i for i in range(10)), 90.7, 90.9, 90.6, 90.8, 91.0, 91.1]
    rates = [0.5, 1.0, *[1.0] * 11, 0.9, 0.9, 1.0, 1.0, 1.0, 1.0]
    history = [
        Candidate(1000 * (i + 1), f"model_{i + 1}", auc, rate)
        for i, (auc, rate) in enumerate(zip(aucs, rates, strict=True))
    ]
    for rule in (first_hit, plateau):
        selection = Selection(rule)
        for candidate in history:
            selection.observe(candidate)
            if selection.delivered:
                break
        assert rule.replay(history) == (candidate, selection.delivered, True)
    stop, delivered, _ = first_hit.replay(history)
    assert (stop.iteration, delivered.iteration) == (4000, 4000)
    # 16000 is the first whose best AUC (90.9 at 15000) is within 0.5 of the best five before
    # (90.4 at 11000); the best qualified checkpoint, not that unqualified one, is delivered.
    stop, delivered, _ = plateau.replay(history)
    assert (stop.iteration, delivered.iteration) == (16000, 13000)
    # Not triggered: the time runs to the end; qualified checkpoints come first.
    assert plateau.replay(history[:15]) == (history[14], history[12], False)
    assert first_hit.replay(history[:1]) == (history[0], history[0], False)
    # The current checkpoint must qualify to stop, but the best qualified one is delivered.
    rows = [(1000, 95, 0.9), (2000, 84, 1.0), (3000, 62, 0.9), (4000, 94, 1.0), (5000, 90, 1.0)]
    history = [Candidate(i, str(i), auc, rate) for i, auc, rate in rows[1:]]
    once = replace(first_hit, consecutive=1)
    assert once.replay(history) == (history[3], history[2], True)
    # 5000 is the first to meet the criterion (4000 gained 10 points), so one more is needed;
    # a validation that misses it restarts the count.
    assert first_hit.replay(history) == (history[3], history[2], False)
    later = [Candidate(i, str(i), 90, rate) for i, rate in ((6000, 0.9), (7000, 1.0), (8000, 1.0))]
    assert first_hit.replay([*history, *later]) == (later[2], history[2], True)
    # An unqualified checkpoint is delivered only when no checkpoint qualified.
    history = [Candidate(i, str(i), auc, rate) for i, auc, rate in rows[:2]]
    assert first_hit.choose(history) == history[1] and first_hit.choose(history[:1]) == history[0]


def test_resumed_training_restores_the_validations_the_window_needs(tmp_path, monkeypatch):
    import json
    from collections import deque
    from types import SimpleNamespace

    import torch

    from leanretarget.physics_retarget.tracking.training.early_stopping import Selection
    from leanretarget.physics_retarget.tracking.training.flashsac import validate_training
    from leanretarget.physics_retarget.tracking.training.validation import Validation

    options = validate_training(
        training_config(
            *PLATEAU,
            "rl_train.early_stopping.min_iterations=0",
            "rl_train.early_stopping.window=2",
            "rl_train.early_stopping.num_rollouts=10",
            "rl_train.early_stopping.required_success_rate=1.0",
        )
    )
    events = tmp_path / "events.jsonl"
    monkeypatch.setenv("H2R_BUILD_EVENTS", str(events))

    def validation(directory):
        directory.mkdir()
        value = Validation.__new__(Validation)
        value.selection, value.log = Selection(options), directory / "validation.jsonl"
        value.task, value.writer = SimpleNamespace(task_id="task"), None
        value.program = SimpleNamespace(sim_dt=1 / 120)
        value.pending, value.candidate = deque(), False
        return value

    def record(value, iteration, auc):
        path = value.log.with_name(f"model_{iteration}.pt")
        torch.save({"update_count": iteration}, path)
        flags = [[True] * 4] * 9 + [[True, True, True, False]]
        value._record(iteration, path, flags, [auc] * 10, 1.0)
        return path

    first = validation(tmp_path / "first")
    record(first, 1000, 90.0)
    checkpoint = record(first, 2000, 90.2)
    record(first, 3000, 99.0)  # past the checkpoint training resumes from
    row = json.loads(first.log.read_text().splitlines()[0])
    assert row["success_counts"]["sr_obj_max"] == 9 and row["sr_obj_max"] == 0.9
    assert row["rollout_success"]["sr_obj_max"] == [True] * 9 + [False]
    assert row["rollout_auc10_all"] == [90.0] * 10

    second = validation(tmp_path / "second")
    second._restore(checkpoint)
    assert [c.iteration for c in second.selection.history] == [1000, 2000]
    assert second.selection.history == first.selection.history[:2]
    assert second.log.read_text().splitlines() == first.log.read_text().splitlines()[:2]
    second._record(3000, second.log.with_name("model_3000.pt"), [[True] * 4] * 10, [90.4] * 10, 1.0)
    assert second.selection.delivered.iteration == 3000
    # Restored validations are milestones of the interrupted run, not of this one.
    names = [json.loads(line)["name"] for line in events.read_text().splitlines()]
    assert names == ["iter-1000", "iter-2000", "iter-3000", "iter-3000"]


def test_asynchronous_validation_delivers_verdicts_in_order_and_stops_on_the_first_hit(tmp_path):
    from collections import deque
    from types import SimpleNamespace

    from leanretarget.physics_retarget.tracking.training.early_stopping import Selection
    from leanretarget.physics_retarget.tracking.training.flashsac import validate_training
    from leanretarget.physics_retarget.tracking.training.validation import Validation

    def verdict(auc, counts=(10, 10, 10, 10)):
        flags = [[rollout < count for count in counts] for rollout in range(10)]
        return flags, [auc] * 10, 1.0

    class Worker:
        """Scores a checkpoint only when the test lets it finish."""

        def __init__(self):
            self.sent, self.ready = deque(), deque()

        def send(self, path):
            self.sent.append(path)

        def finish(self, *result):
            self.sent.popleft()
            self.ready.append(verdict(*result))

        def poll(self):
            return bool(self.ready)

        def recv(self):
            return self.ready.popleft()

    options = validate_training(
        training_config(
            *FIRST_HIT,
            "rl_train.early_stopping.asynchronous=true",
            "rl_train.early_stopping.start_iteration=2000",
            "rl_train.early_stopping.interval=1000",
            "rl_train.early_stopping.num_rollouts=10",
        )
    )
    validation = Validation.__new__(Validation)
    validation.selection, validation.budget = Selection(options), 6000
    validation.iterations = options.iterations(6000)
    validation.log, validation.writer = tmp_path / "validation.jsonl", None
    validation.task = SimpleNamespace(task_id="task")
    validation.pending, validation.connection = deque(), Worker()
    validation.worker, validation.candidate = object(), False
    worker = validation.connection
    failed = (10, 10, 9, 10)

    assert not validation.on_checkpoint(1000, "model_1000.pt") and not worker.sent
    assert not validation.on_checkpoint(2000, "model_2000.pt")
    # Training continues: nothing is decided until the worker answers.
    assert not validation.should_stop(2100) and len(validation.selection.history) == 0
    worker.finish(90.0, failed)
    assert not validation.should_stop(2200) and validation.selection.best.iteration == 2000
    # The last verdict missed the success requirement, so these do not wait either.
    assert not validation.on_checkpoint(3000, "model_3000.pt")
    assert not validation.on_checkpoint(4000, "model_4000.pt")
    worker.finish(90.5)
    # One validation met the criterion: the next may stop training, so it is awaited.
    assert not validation.should_stop(4100) and validation.candidate
    # Not yet for 5000: the verdict of 4000 is still out.
    assert not validation.on_checkpoint(5000, "model_5000.pt")
    worker.finish(90.2)
    assert validation.should_stop(5100)
    assert validation.selection.delivered.iteration == 3000
    # A later checkpoint's verdict is not needed once training has stopped.
    worker.finish(99.0)
    assert validation.should_stop(5101) and len(validation.selection.history) == 3
    assert validation.selection.summary(5101)["selected_iteration"] == 3000
    assert len(validation.log.read_text().splitlines()) == 3

    # After a verdict that met the criterion, the next checkpoint may stop training: the
    # learner waits for its verdict and stops at that checkpoint.
    validation.selection, validation.pending = Selection(options), deque()
    validation.candidate = False
    worker.sent.clear()
    worker.ready.clear()
    validation.on_checkpoint(2000, "model_2000.pt")
    worker.finish(90.0)
    assert not validation.should_stop(2100) and not validation.candidate  # no gain to judge yet
    validation.on_checkpoint(3000, "model_3000.pt")
    worker.finish(90.5)
    assert not validation.should_stop(3100) and validation.candidate
    worker.ready.append(verdict(90.7))  # scored while the learner waits
    assert validation.on_checkpoint(4000, "model_4000.pt")
    assert validation.selection.delivered.iteration == 4000 and not validation.pending

    # The budget's last checkpoint waits for every outstanding verdict.
    validation.selection, validation.pending = Selection(options), deque()
    validation.candidate = False
    worker.sent.clear()
    worker.ready.clear()
    validation.on_checkpoint(5000, "model_5000.pt")
    worker.finish(80.0, (0, 0, 0, 0))
    worker.ready.append(verdict(70.0, (0, 0, 0, 0)))  # the final checkpoint's verdict
    assert not validation.on_checkpoint(6000, "model_6000.pt")
    assert len(validation.selection.history) == 2 and not validation.pending
    assert validation.selection.summary(6000)["selection_reason"] == "best_auc_at_budget"


def test_reference_timestep_replay_requires_uniform_one_step_sampling():
    from leanretarget.physics_retarget.tracking.training.flashsac import validate_training

    cfg = {**training_config(), "replay_sampling": "uniform_timestep"}
    validate_training(cfg)
    with pytest.raises(ValueError, match="decay_step=0"):
        validate_training({**cfg, "algo_params": {**cfg["algo_params"], "decay_step": 1}})


def test_options_are_strict_except_for_what_saved_configurations_carry(tmp_path):
    from leanretarget.physics_retarget.tracking.deployment import read_context
    from leanretarget.physics_retarget.tracking.training.flashsac import validate_training

    cfg = training_config()
    with pytest.raises(ValueError, match="requires exactly"):
        validate_training({**cfg, "misspelled": True})
    # Saved before the actor average existed.
    validate_training({key: value for key, value in cfg.items() if key != "actor_ema"})
    # The learnable base action was removed: it may be named, but not be enabled.
    for saved in (None, {"enabled": False, "lr": 5.0e-4}):
        validate_training({**cfg, "base_action": saved})
    for saved in ({"enabled": True}, {"learn": True}):
        with pytest.raises(ValueError, match="base_action was removed"):
            validate_training({**cfg, "base_action": saved})
    context = tmp_path / "deployment.json"
    context.write_text('{"network": {"base_action": {}}}')
    with pytest.raises(ValueError, match="learnable base action"):
        read_context(context)
