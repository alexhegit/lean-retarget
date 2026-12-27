"""Method-local FlashSAC assembly using UniLab's tensor-native task and runner."""

from __future__ import annotations

import json
import multiprocessing
import shutil
import tempfile
import time
from collections.abc import Mapping
from functools import partial
from pathlib import Path

from leanretarget.fields import file_sha256, json_fingerprint
from leanretarget.physics_retarget.tracking.registry import TASK_NAME, make_task
from leanretarget.physics_retarget.tracking.task_spec import load_task_program
from leanretarget.physics_retarget.tracking.training.early_stopping import EarlyStopping
from leanretarget.physics_retarget.tracking.training.results import (
    TrainingLaunch,
    assemble_training_result,
    controller_compatibility,
    request_provenance,
    runtime_metadata,
    validate_scene_closure,
    write_json,
)


def validate_training(training: Mapping[str, object]) -> EarlyStopping | None:
    """Reject misspelled or unsupported options before materializing a scene."""
    fields = {
        "training": """algorithm num_envs max_iterations save_interval resume_checkpoint
            logger log_dir batch_size replay_buffer_n learning_starts updates_per_step
            policy_frequency policy_before_critic target_frequency gamma tau actor_lr
            critic_lr actor_hidden_dim critic_hidden_dim num_atoms obs_normalization
            algo_params runtime""",
        "algo_params": """actor_num_blocks critic_num_blocks actor_normalize_parameters
            actor_std_mode initial_normalized_std log_std_min log_std_max
            critic_normalize_parameters actor_bc_alpha actor_noise_zeta_mu actor_noise_zeta_max
            normalize_reward normalized_g_max critic_min_v critic_max_v temp_initial_value
            temp_target_sigma temp_target_entropy learning_rate_init learning_rate_peak
            learning_rate_end learning_rate_warmup_steps learning_rate_decay_steps n_step
            decay_step replay_min_weight replay_num_buckets amp_dtype use_compile
            compile_full_objectives use_whole_cycle_cuda_graph fuse_learner_steps""",
        "runtime": """use_amp env_steps_per_sync replay_prefetch_mode replay_storage_dtype
            collector_tensor_device inference_slot_capacity collector_metrics_interval
            replay_ingress_depth replay_ingress_slot_rows log_interval trace_enabled
            trace_output_dir trace_thread_time trace_cuda_events nan_guard torch_threads""",
    }
    for name, names in fields.items():
        value = training if name == "training" else training[name]
        if name == "runtime" and isinstance(value, Mapping) and "replay_sampling" in value:
            raise ValueError("move runtime.replay_sampling to training.replay_sampling")
        expected = set(names.split())
        optional = (
            {
                "base_action",
                "replay_sampling",
                "actor_ema",
                "early_stopping",
                "collector_step_graph",
                "collector_reset_graph",
                "collector_early_start",
            }
            if name == "training"
            else set()
        )
        if (
            not isinstance(value, Mapping)
            or not expected <= set(value)
            or set(value) - expected - optional
        ):
            raise ValueError(f"FlashSAC {name} requires exactly: {sorted(expected)}")
    from leanretarget.physics_retarget.tracking.algos.flashsac.actor import validate_policy_std

    params = training["algo_params"]
    stopping = None
    if "early_stopping" in training:
        try:
            options = EarlyStopping(**training["early_stopping"])
        except TypeError as error:
            raise ValueError(f"Invalid FlashSAC early_stopping options: {error}") from error
        if options.enabled:
            stopping = options
    # Configurations saved before December 25, 2026 carry the removed learnable base action.
    if training.get("base_action") and training["base_action"].get("enabled") is not False:
        raise ValueError("training.base_action was removed; use the commit it was trained with")
    actor_ema = training.get("actor_ema", 0.0)
    if (
        isinstance(actor_ema, bool)
        or not isinstance(actor_ema, (int, float))
        or not (0 <= actor_ema < 1)
    ):
        raise ValueError("FlashSAC actor_ema must be a decay in [0, 1); 0 disables it")
    replay_sampling = training.get("replay_sampling")
    if replay_sampling not in (None, "uniform_transition", "uniform_timestep"):
        raise ValueError("replay_sampling must be null, uniform_transition or uniform_timestep")
    if replay_sampling is not None and (params["n_step"] != 1 or params["decay_step"] != 0):
        raise ValueError("Reference timestep replay requires n_step=1 and decay_step=0")
    if not isinstance(params["fuse_learner_steps"], bool):
        raise ValueError("FlashSAC fuse_learner_steps must be a boolean")
    if params["actor_std_mode"] not in ("state_independent", "state_dependent"):
        raise ValueError("FlashSAC actor_std_mode must be state_independent or state_dependent")
    validate_policy_std(
        params["actor_std_mode"],
        params["initial_normalized_std"],
        params["log_std_min"],
        params["log_std_max"],
    )
    checkpoint = training["resume_checkpoint"]
    if checkpoint is not None and not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    for name in (
        "num_envs",
        "max_iterations",
        "save_interval",
        "batch_size",
        "replay_buffer_n",
        "learning_starts",
        "updates_per_step",
        "policy_frequency",
        "target_frequency",
    ):
        value = training[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"FlashSAC {name} must be a positive integer")
    if training["learning_starts"] > training["replay_buffer_n"]:
        raise ValueError("FlashSAC warmup cannot exceed replay capacity in vector steps")
    peak = training["algo_params"]["learning_rate_peak"]
    if peak <= 0 or training["actor_lr"] != peak or training["critic_lr"] != peak:
        raise ValueError(
            "UniLab FlashSAC uses one LR schedule; configure algo_params.learning_rate_* "
            "and keep actor_lr/critic_lr equal to learning_rate_peak"
        )
    return stopping


def make_flashsac_env(
    num_envs: int,
    env_cfg_override: dict | None,
    *,
    task_spec_path: Path,
    sim_backend: str,
    device: str,
    collector_tensor_device: str = "auto",
    log_dir: Path | None = None,
    log_interval: int = 1,
    full_sequence_stats=None,
    iteration_clock=None,
    record_reference_steps: bool = False,
    segment_diagnostics_dir: Path | None = None,
    voc_curriculum: bool = False,
    step_graph_stats=None,
):
    """Pickleable factory: register the task in probes and each spawned collector."""
    environment = make_task(
        task_spec_path,
        sim_backend=sim_backend,
        num_envs=num_envs,
        device=device,
        env_cfg_override={
            **(env_cfg_override or {}),
            "record_reference_steps": record_reference_steps,
            "segment_diagnostics": segment_diagnostics_dir is not None,
        },
        collector_tensor_device=collector_tensor_device,
    )
    if (
        log_dir is not None
        or full_sequence_stats is not None
        or segment_diagnostics_dir is not None
        or voc_curriculum
    ):
        from leanretarget.physics_retarget.tracking.training.logging import FlashSACLoggingEnv

        return FlashSACLoggingEnv(
            environment,
            log_dir,
            log_interval,
            full_sequence_stats=full_sequence_stats,
            iteration_clock=iteration_clock,
            segment_diagnostics_dir=segment_diagnostics_dir,
            voc_curriculum=voc_curriculum,
            step_graph_stats=step_graph_stats,
        )
    return environment


def train_flashsac(
    *,
    job_path: Path,
    training: Mapping[str, object],
    collector: Mapping[str, object],
    configuration: Mapping[str, object],
    seed: int,
    log_dir: Path,
) -> TrainingLaunch:
    """Train with a spawned collector, then build the existing Controller contract."""
    from omegaconf import OmegaConf
    from unilab.base.process_device import (
        configure_backend_process_device,
        resolve_backend_process_device,
    )
    from unilab.rl.algos.flash_sac.double_buffer import (
        build_double_buffer_runner as build_flashsac_double_buffer_runner,
    )
    from unilab.rl.runtime.offpolicy.thread_budget import (
        apply_torch_thread_runtime,
        resolve_torch_thread_runtime,
    )
    from unilab.training import resolve_nan_guard_cfg
    from unilab.training.experiment import _json_safe
    from unilab.training.tensor_runtime import (
        resolve_collector_tensor_placement,
        resolve_runtime_settings,
        select_collector_tensor_device,
    )
    from unilab.training.tensor_runtime_hooks import tensor_nan_guard_factory

    from leanretarget.physics_retarget.tracking.algos.flashsac.deployment import policy_spec
    from leanretarget.physics_retarget.tracking.backend.device import configure_process_device
    from leanretarget.physics_retarget.tracking.deployment import write_context
    from leanretarget.physics_retarget.tracking.training.logging import (
        full_sequence_summary,
        install_learner_logging,
    )

    stopping = validate_training(training)
    backend = configuration["rl_train"]["simulator"]
    sim_backend, device = backend["sim_backend"], backend["device"]
    from inspect import signature

    from unilab.rl.runtime.offpolicy.double_buffer_runner import DoubleBufferOffPolicyRunner

    # Options of the UniLab runner that older UniLab sources do not have.
    learn_parameters = signature(DoubleBufferOffPolicyRunner.learn).parameters
    if stopping:
        if sim_backend != "mjwarp":
            raise ValueError("Non-MJWarp training requires training.early_stopping.enabled=false")
        if not {"checkpoint_iterations", "on_checkpoint"} <= learn_parameters.keys():
            raise RuntimeError(
                "FlashSAC early stopping requires UniLab with checkpoint_iterations and "
                "on_checkpoint support (UniLab >= 1.7.2). Upgrade UniLab or "
                "set rl_train.early_stopping.enabled=false."
            )
    configure_process_device(sim_backend, device)
    task_spec = job_path / "task_spec.json"
    program = load_task_program(task_spec)
    sampling_mode = program.lifecycle["failure_sampling"].get("mode")
    if sampling_mode in {"success_guided_sampling", "supermimic_sampling"}:
        # Time spans were converted once from seconds at the method boundary.
        # Scene construction must preserve that reference clock.
        reference = configuration["rl_train"]["task"]["reference"]
        reference_fps = reference["task_fps"]
        if program.task_fps != reference_fps:
            raise ValueError("reset sampling requires the configured reference control frequency")
    replay_sampling = training.get("replay_sampling")
    manifest = json.loads(program.scene_manifest.read_text())
    validate_scene_closure(job_path, manifest)
    provenance = request_provenance(manifest, json.loads(task_spec.read_text()), program)
    provenance.update(
        configuration_fingerprint=json_fingerprint(configuration),
        scene_manifest_sha256=file_sha256(program.scene_manifest),
        scene_closure_fingerprint=json_fingerprint(manifest["files"]),
    )
    provenance["request_fingerprint"] = json_fingerprint(
        {
            **provenance,
            "training": dict(training),
            "seed": seed,
            "task_spec_sha256": file_sha256(task_spec),
            "task_arrays_sha256": file_sha256(job_path / "task_arrays.npz"),
        }
    )
    recipe = {
        **training,
        "seed": seed,
        "device": device,
        "log_dir": str(log_dir),
    }
    cfg = OmegaConf.create(
        {
            "algo": {
                **{
                    k: v
                    for k, v in training.items()
                    if k
                    not in {
                        "algorithm",
                        "runtime",
                        "logger",
                        "log_dir",
                        "resume_checkpoint",
                        "base_action",
                        "replay_sampling",
                        "actor_ema",
                        "early_stopping",
                        "collector_step_graph",
                        "collector_reset_graph",
                        "collector_early_start",
                    }
                },
                "algo": training["algorithm"],
                "seed": seed,
            },
            "training": {**training["runtime"], "task_name": TASK_NAME, "sim_backend": sim_backend},
        }
    )
    params = training["algo_params"]
    threads = resolve_torch_thread_runtime(cfg.training.torch_threads)
    apply_torch_thread_runtime(threads, role="learner")
    nan_guard = resolve_nan_guard_cfg(cfg.training)
    log_dir.mkdir(parents=True, exist_ok=True)
    policy = policy_spec(program, training)
    compatibility = controller_compatibility(provenance, program, sim_backend=sim_backend)
    capacity = {k: backend[k] for k in ("mjwarp_nconmax", "mjwarp_njmax") if k in backend}
    write_context(
        log_dir / "deployment",
        task_spec,
        Path(manifest["inputs"]["robot_kinematic_reference"]["path"]),
        recipe,
        policy.to_mapping(),
        compatibility.to_mapping(),
        backend_env_options=capacity,
    )
    root = Path(tempfile.mkdtemp(prefix="leanretarget-tracking-flashsac-"))
    runner = None
    validation = None
    voc_curriculum = collector["voc_curriculum"]
    # Stay unset through replay warmup, including warmup after checkpoint resume.
    iteration_clock = (
        multiprocessing.get_context("spawn").Value("q", -1)
        if (
            training["logger"] == "tensorboard"
            or voc_curriculum is not None
        )
        else None
    )
    full_sequence_stats = (
        multiprocessing.get_context("spawn").Array("q", [0, 0, 0, 0])
        if program.lifecycle["full_sequence_probability"] > 0
        else None
    )
    # The collector reports [supported, captured segments, replays, reset graph captured,
    # reset graph replays] at shutdown.
    step_graph = bool(training.get("collector_step_graph", True))
    # Opt-in: UniLab's masked autoreset as one captured graph (supported tasks only).
    reset_graph = bool(training.get("collector_reset_graph", False))
    step_graph_stats = (
        multiprocessing.get_context("spawn").Array("q", [0, 0, 0, 0, 0]) if step_graph else None
    )
    started = time.monotonic()
    try:
        learn_options = {}
        if stopping:
            from leanretarget.physics_retarget.tracking.training.validation import Validation

            # Without the runner's stop poll, a verdict could only stop training at the
            # next checkpoint; validation then stays in this process.
            asynchronous = stopping.asynchronous and "should_stop" in learn_parameters
            validation = Validation(
                program, log_dir, device, training, stopping, asynchronous=asynchronous,
            )
            learn_options = {
                "checkpoint_iterations": validation.iterations,
                "on_checkpoint": validation.on_checkpoint,
                **({"should_stop": validation.should_stop} if asynchronous else {}),
            }
        if (
            training.get("collector_early_start", True)
            and "start_collector_before_prepare" in learn_parameters
        ):
            learn_options["start_collector_before_prepare"] = True
        runner = build_flashsac_double_buffer_runner(
            cfg,
            env_factory=partial(
                make_flashsac_env,
                task_spec_path=task_spec,
                sim_backend=sim_backend,
                device=device,
                collector_tensor_device=select_collector_tensor_device(cfg),
                log_dir=log_dir if training["logger"] == "tensorboard" else None,
                log_interval=cfg.training.log_interval * cfg.training.env_steps_per_sync,
                full_sequence_stats=full_sequence_stats,
                iteration_clock=iteration_clock,
                record_reference_steps=replay_sampling is not None,
                segment_diagnostics_dir=(
                    log_dir / "segment_diagnostics" if collector["segment_diagnostics"] else None
                ),
                voc_curriculum=voc_curriculum is not None,
                step_graph_stats=step_graph_stats,
            ),
            env_cfg_override={
                **capacity,
                "collector_horizon_steps": collector["collector_horizon_steps"],
                "reset_stabilization": collector["reset_stabilization"],
                "voc_curriculum": voc_curriculum,
                "collector_step_graph": step_graph,
                "collector_reset_graph": reset_graph,
                "numerical_failure_dir": str(log_dir / "numerical_failures"),
            },
            replay_prefetch_mode=cfg.training.replay_prefetch_mode,
            device=device,
            nan_guard_cfg=nan_guard,
            nan_guard_factory=tensor_nan_guard_factory if nan_guard else None,
            torch_thread_runtime=threads,
            backend_device_resolver=resolve_backend_process_device,
            backend_device_configurer=configure_backend_process_device,
            runtime_settings=resolve_runtime_settings(
                cfg, algo_name="FlashSAC", num_envs=training["num_envs"]
            ),
            inference_placement=resolve_collector_tensor_placement(
                cfg, device=device, algo_name="FlashSAC"
            ),
        )
        from leanretarget.physics_retarget.tracking.algos.flashsac.learner import (
            install_residual_flashsac_actor,
        )

        # UniLab builds the fused steps and the half-row objectives itself from the two
        # algo_params flags. The residual head replaces the actor's parameters afterwards, so it
        # gets the same optimizer and normalization kernels (flat_adam).
        install_residual_flashsac_actor(
            runner.learner,
            std_mode=params["actor_std_mode"],
            initial_normalized_std=params["initial_normalized_std"],
            log_std_min=params["log_std_min"],
            log_std_max=params["log_std_max"],
            flat_adam=params["fuse_learner_steps"],
        )
        if replay_sampling is not None:
            from leanretarget.physics_retarget.tracking.algos.flashsac.replay import (
                install_reference_replay,
            )

            install_reference_replay(
                runner, training=training, frame_count=program.frame_count,
                stabilization=collector["reset_stabilization"], log_dir=log_dir,
            )
        if training.get("actor_ema", 0.0) > 0:
            from leanretarget.physics_retarget.tracking.algos.flashsac.ema import install_actor_ema

            install_actor_ema(runner, training["actor_ema"])
        install_learner_logging(runner, iteration_clock=iteration_clock)
        runner.learn(
            max_iterations=training["max_iterations"],
            save_interval=training["save_interval"],
            log_dir=str(log_dir),
            logger_type=training["logger"],
            resume_checkpoint=training["resume_checkpoint"],
            **learn_options,
        )
        # Match UniLab's summary writer: runtime manifests may contain torch.device.
        summary = _json_safe(runner.last_run_summary)
        if full_sequence_stats is not None:
            summary["full_sequence"] = full_sequence_summary(full_sequence_stats)
        if step_graph_stats is not None:
            summary.setdefault("runtime_manifest", {})["collector_step_graph"] = {
                "supported": bool(step_graph_stats[0]),
                "captured_segments": step_graph_stats[1],
                "replays": step_graph_stats[2],
                # UniLab's masked autoreset captured as one graph (supported tasks).
                "reset_graph_captured": bool(step_graph_stats[3]),
                "reset_graph_replays": step_graph_stats[4],
            }
        if validation and summary["status"] == "completed":
            summary.update(validation.selection.summary(summary["completed_iterations"]))
        write_json(log_dir / "flashsac_summary.json", summary)
        if summary["status"] != "completed":
            raise RuntimeError(f"FlashSAC training ended with status={summary['status']}")
        checkpoint = root / "checkpoint.pt"
        shutil.copyfile(summary.get("selected_checkpoint", summary["last_checkpoint"]), checkpoint)
        runtime = {
            **runtime_metadata(device, sim_backend=sim_backend),
            "execution_model": "learner_with_spawned_collector",
        }
        trainer = {"configuration": recipe, "configuration_fingerprint": json_fingerprint(recipe)}
        result = assemble_training_result(
            root=root,
            result={
                "sim_backend": sim_backend,
                "request_fingerprint": provenance["request_fingerprint"],
                "algorithm": "flashsac",
                "training": summary,
            },
            checkpoint_path=checkpoint,
            checkpoint_sha256=file_sha256(checkpoint),
            policy=policy,
            compatibility=compatibility,
            trainer=trainer,
            configuration=configuration,
            runtime=runtime,
            provenance=provenance,
        )
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    finally:
        if runner is not None:
            runner.close()
        if validation is not None:
            validation.close()
    return TrainingLaunch(root, time.monotonic() - started, result)
