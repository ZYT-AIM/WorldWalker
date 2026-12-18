from .agent_models import DEFAULT_AGENT_PROFILE
from .benchmarks import DATASETS, JOINT, OBJECTNAV
from worldwalker_harness.simulators.four_views import TOOL_VIEW_SETTINGS, VIEW_SETTINGS

STRICT_ISOLATION = "workspace-public-https-v3"
LEGACY_ISOLATION = "legacy"
TOOL_SETTINGS = tuple(TOOL_VIEW_SETTINGS)
MULTI_VIEW_DATASETS = DATASETS
DEFAULTS = dict(
    datasets="r2r,rxr",
    split="val_unseen",
    workers=32,
    render_mode="batch",
    timeout=0,
    max_tool_calls=100,
    tool_setting="single-view",
    isolation=STRICT_ISOLATION,
    thinking_level="medium",
)
CONTROLLER_CONFIG = dict(
    model="qwen35b", driver="react", mode="think", maxtools=10, temp=None
)


def worker_limit(profile=DEFAULT_AGENT_PROFILE):
    return 256 if profile in ("qwen36-35b",) else 32


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    unknown = (
        set(config)
        - set(DEFAULTS)
        - {
            "server_job_id",
            "server_timeout",
            "server_status_file",
            "manifest",
            "resume_from",
            "agent_profile",
            "agent_server_job_id",
            "agent_server_status_file",
            "agent_acceptance_file",
            "layout",
            "controller_model_url",
            "checkpoint",
            "shared_archive_root",
            "assignment",
        }
    )
    if unknown:
        raise ValueError("unsupported config keys: " + ", ".join(sorted(unknown)))
    if bool(config.get("shared_archive_root")) != bool(config.get("assignment")):
        raise ValueError("shared archives require a locked assignment")
    if config.get("assignment"):
        from worldwalker_harness.deployment.dlc.checkpoints import TEST_MODELS

        local = config.get("agent_profile") in TEST_MODELS and bool(config.get("checkpoint"))
        from worldwalker_harness.evaluation.agent_models import model_choice

        gateway = bool(model_choice(config.get("agent_profile", DEFAULT_AGENT_PROFILE)).get("gateway"))
        joint = (
            config.get("datasets") == "r2r,rxr,objectnav"
            and config.get("split") == "train"
            and (local or gateway)
        )
        if (
            config.get("datasets") != "objectnav"
            and (not joint)
            or not 1 <= config.get("workers", DEFAULTS["workers"]) <= (32 if local or joint else 16)
        ):
            raise ValueError(
                "distributed ObjectNav supports 1..16 workers per task; joint train and checkpoint GPU support 1..32"
            )
    if config.get("assignment") and config.get("split") != "train":
        raise ValueError("assignments are only available for training rollouts")
    split = "val" if config.get("datasets") == "hm3d_v2" else DEFAULTS["split"]
    config = {**DEFAULTS, "split": split, **config}
    from worldwalker_harness.deployment.dlc.checkpoints import bind_checkpoint

    bind_checkpoint(config.get("agent_profile", DEFAULT_AGENT_PROFILE), config.get("checkpoint"))
    from worldwalker_harness.deployment.dlc.layout import validate_layout

    validate_layout(
        config.get("layout", "full"),
        config.get("agent_profile", DEFAULT_AGENT_PROFILE),
        config.get("controller_model_url"),
    )
    if config["tool_setting"] not in TOOL_SETTINGS:
        raise ValueError("tool_setting must be " + ", ".join(TOOL_SETTINGS))
    if config["tool_setting"] in TOOL_VIEW_SETTINGS and config["isolation"] != STRICT_ISOLATION:
        raise ValueError(f"{config['tool_setting']} requires strict isolation")
    if config["tool_setting"] in VIEW_SETTINGS and (
        config.get("layout") != "lean" or config["datasets"] not in MULTI_VIEW_DATASETS
    ):
        raise ValueError(f"{config['tool_setting']} requires lean R2R/RxR or mesh ObjectNav")
    if config["thinking_level"] not in ("off", "minimal", "low", "medium", "high", "xhigh", "max"):
        raise ValueError("thinking_level must be off, minimal, low, medium, high, xhigh or max")
    elif config["thinking_level"] == "off":
        from worldwalker_harness.evaluation.agent_models import validate_thinking_level

        validate_thinking_level(config.get("agent_profile", DEFAULT_AGENT_PROFILE), "off")
    from worldwalker_harness.evaluation.agent_models import validate_agent_config

    validate_agent_config(config)
    for key in ("workers", "server_timeout", "max_tool_calls"):
        value = config.get(key, 2400)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config.get("layout") == "lean":
        if config["workers"] > 32:
            raise ValueError("lean layout supports at most 32 concurrent workers")
    if type(config["timeout"]) is not int or config["timeout"] < 0:
        raise ValueError("timeout must be >= 0; 0 disables the episode wall clock")
    maximum = worker_limit(config.get("agent_profile", DEFAULT_AGENT_PROFILE))
    if config["workers"] > maximum:
        raise ValueError(f"workers must not exceed {maximum} for this model")
    datasets = config["datasets"]
    if datasets not in DATASETS:
        raise ValueError("unknown navigation datasets")
    if config["render_mode"] not in ("batch", "display"):
        raise ValueError("invalid render mode")
    if config["split"] != "train":
        if config["split"] != ("val" if datasets == "hm3d_v2" else "val_unseen"):
            raise ValueError("split does not match the benchmark")
        requires_catalog = datasets in (*OBJECTNAV, "objectnav", JOINT)
        if bool(config.get("manifest")) != requires_catalog:
            raise ValueError("Supply a catalog exactly when evaluating ObjectNav")
    return config
