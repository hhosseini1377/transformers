"""Run settings shared by notebooks and scripts, so different setups are compared on identical settings.

`RunConfig` defines every setting and its default. An experiment is a YAML file in `edgemoe/configs/` that overrides
some of them; everything that runs the model reads the same file:

    cfg = load_config("compare")                  # edgemoe/configs/compare.yaml
    cfg = load_config("compare", new_tokens=32)   # one-off override, recorded with the run
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .cache.allocation import resolve_capacity


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

# outputs/runs/ is split by kind of run (outputs/runs/moved.json maps the old flat names to these folders):
#   factored_lru            factored gates trained under LRU            factored_learned_evict  gates with a learned
#   remoe                   ReMoE router training                                               eviction policy, joint
#   benchmarks              offloaded benchmarks, live evaluations                              runs, closed-loop evals
#   baselines               bias sweeps (logit_scales.json)             eviction_offline        offline eviction studies
#   reports                 written analyses and plots                  legacy                  superseded runs
# Models other than the default one (models.DEFAULT_MODEL_NAME) get the same folders one level down:
# outputs/runs/<model tag>/<category> (e.g. outputs/runs/deepseek_v2_lite_chat/factored_lru).
RUNS_ROOT = REPO_ROOT / "outputs" / "runs"
TRAINING_RUN_DIRS = ("factored_lru", "factored_learned_evict", "remoe")
RUN_CATEGORIES = (*TRAINING_RUN_DIRS, "benchmarks", "baselines", "eviction_offline", "reports", "legacy")


def model_runs_root(model: str | None = None) -> Path:
    """outputs/runs for the default model (or `model=None`), outputs/runs/<model tag> for others."""
    from .models import model_tag

    tag = model_tag(model) if model else ""
    return RUNS_ROOT / tag if tag else RUNS_ROOT


def runs_dir(category: str, model: str | None = None) -> str:
    """The folder of one kind of run, for `model` (see `model_runs_root`)."""
    return str(model_runs_root(model) / category)


def results_dir(output_dir: str, category: str) -> str:
    """Where a non-training result goes: its category folder, unless `output_dir` was set to something else than
    a model's runs root or one of its training categories (then it is used as given)."""
    out = Path(output_dir).resolve()
    root = out.parent if out.name in TRAINING_RUN_DIRS else out
    if root == RUNS_ROOT.resolve() or root.parent == RUNS_ROOT.resolve() and root.name not in RUN_CATEGORIES:
        return str(root / category)
    return output_dir


def _model_output_dir(output_dir: str, model: str) -> str:
    """A default output folder (outputs/runs/<category>) moved to `model`'s runs root; anything else unchanged."""
    out = Path(output_dir).resolve()
    if out.parent == RUNS_ROOT.resolve() and out.name in RUN_CATEGORIES:
        return runs_dir(out.name, model)
    return output_dir


@dataclass(frozen=True)
class RunConfig:
    # model and placement
    model: str = str(REPO_ROOT / "models_files" / "Qwen3.6-35B-A3B")
    device: str = "cuda:0"  # baseline: device_map; offloaded: GPU for the cache and the non-expert weights

    # generation
    prompt: str = "Explain why the sky is blue in three sentences."
    new_tokens: int = 128
    do_sample: bool = False
    enable_thinking: bool = False
    seed: int = 0

    # offloading (ignored by the baseline)
    capacity: int = 64  # per layer: an int, a list (one per layer) or an allocation file (cache/allocation.py)
    policy: str = "lru"
    gate: bool = True
    scratch_slots: int = 16

    # outputs
    output_dir: str = str(RUNS_ROOT / "benchmarks")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def __post_init__(self):
        object.__setattr__(self, "output_dir", _model_output_dir(self.output_dir, self.model))


# settings that also take values of other types than their default's
FLEXIBLE_TYPES = {"capacity": (int, list, str)}  # cache/allocation.py: one int, one per layer, or an allocation file

# settings baked in when the model is loaded; changing them requires a reload
LOAD_FIELDS = ("model", "device", "capacity", "policy", "gate", "scratch_slots")


def config_path(name_or_path: str | Path) -> Path:
    """A path to a YAML file, or the name of one in `edgemoe/configs/` (without `.yaml`)."""
    path = Path(name_or_path)
    if path.suffix in (".yaml", ".yml"):
        return path
    return CONFIG_DIR / f"{name_or_path}.yaml"


def _load(cls, name_or_path: str | Path, overrides: dict):
    """`cls` defaults, overridden by the YAML file, overridden by `overrides`. Unknown or mistyped keys raise."""
    path = config_path(name_or_path)
    with open(path) as f:
        values = yaml.safe_load(f) or {}
    if not isinstance(values, dict):
        raise ValueError(f"{path} must contain a mapping of settings")
    values.update(overrides)

    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise ValueError(f"Unknown settings {unknown} in {path}; valid settings are {sorted(fields)}")
    defaults = cls()
    for name, value in values.items():
        expected = type(getattr(defaults, name))
        if name in FLEXIBLE_TYPES and type(value) in FLEXIBLE_TYPES[name]:
            if not (isinstance(value, str) and value.strip().isdigit()):  # a quoted number is a typo, not a path
                continue
        # bool is a subclass of int, so check it explicitly
        if type(value) is not expected and not (expected is float and type(value) is int):
            raise TypeError(f"Setting {name!r} in {path} should be {expected.__name__}, got {value!r}")
    return cls(**values)


def load_config(name_or_path: str | Path = "compare", **overrides) -> RunConfig:
    """`RunConfig` from a YAML file in `edgemoe/configs/` (or a path), with optional keyword overrides."""
    return _load(RunConfig, name_or_path, overrides)


def check_load_settings(loaded: RunConfig, current: RunConfig) -> None:
    """Raise if settings that were fixed at load time changed since, i.e. the loaded model no longer matches."""
    changed = {
        f: (getattr(loaded, f), getattr(current, f)) for f in LOAD_FIELDS if getattr(loaded, f) != getattr(current, f)
    }
    if changed:
        details = ", ".join(f"{f}: {old!r} -> {new!r}" for f, (old, new) in changed.items())
        raise RuntimeError(f"Load-time settings changed since the model was loaded ({details}); reload the model")


@dataclass(frozen=True)
class TrainConfig:
    """Settings for training the cache-aware gates (`moe_offload.train`)."""

    # model and placement
    model: str = str(REPO_ROOT / "models_files" / "Qwen3.6-35B-A3B")
    device_map: str = "auto"  # training holds every expert on the GPUs (simulated mode): ~70 GB in bf16
    gradient_checkpointing: bool = True

    # data (built by scripts/build_dataset.py)
    dataset: str = str(REPO_ROOT / "data" / "chat_v1")
    max_prompt_tokens: int = 512
    max_answer_tokens: int = 512

    # cache simulated during training
    capacity: int = 64  # per layer: an int, a list (one per layer) or an allocation file (cache/allocation.py)
    policy: str = "lru"
    cache_init: str = "carry"  # carry: keep the cache between sequences; empty: cold start per sequence
    mask_iterations: int = 1  # routing -> replay rounds per step to compute the masks with the current gate
    # learned eviction policy for the simulated cache (scorer.pt from train_eviction.py); empty: `policy` (LRU/LFU)
    eviction_scorer: str = ""
    # start from a trained gate (a checkpoint with the same gate settings) instead of the original router
    init_checkpoint: str = ""

    # gate: "linear" (same cache bonus for every token), "token_scaled" (per-token strength from the hidden state and
    # the router's k/k+1 gap) or "factored" (configurable bonus and per-token strength from cache-aware features)
    gate_type: str = "linear"
    # factored gate only (see CacheAwareRouter)
    gate_bonus: str = "diag_lowrank"  # full | diag | diag_lowrank | stand_in (or an ablation of it, see gate.py)
    gate_bonus_rank: int = 8
    gate_features: list = field(
        default_factory=lambda: ["margin_to_cached", "weakest_weight", "misses_in_topk", "topm_entropy"]
    )
    gate_scale_hidden: bool = False
    feature_calibration_sequences: int = 32  # training sequences used to standardize the gate features

    # loss: KL(teacher || student) + lam * expected miss mass
    lam: float = 0.1
    kl_positions: str = "answer"  # answer: only positions predicting answer tokens; all: every position
    miss_loss: str = "all"  # all: probability on every uncached expert; top_m: share of uncached within the top-m
    miss_top_m: int = 16

    # optimization (only the gates' residency weights unless train_hidden_weights)
    lr: float = 1.0e-3
    weight_decay: float = 0.0
    steps: int = 3000  # optimizer steps
    grad_accum: int = 8  # sequences per optimizer step
    grad_clip: float = 1.0
    train_hidden_weights: bool = False
    seed: int = 0

    # bookkeeping
    log_every: int = 10
    eval_every: int = 500
    eval_sequences: int = 64
    save_every: int = 500
    output_dir: str = str(RUNS_ROOT / "factored_lru")  # gates with a learned eviction policy: factored_learned_evict

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def gate_options(self) -> dict:
        """Arguments for `attach_gate()`."""
        return {
            "gate_type": self.gate_type,
            "bonus": self.gate_bonus,
            "bonus_rank": self.gate_bonus_rank,
            "scale_features": list(self.gate_features),
            "scale_hidden": self.gate_scale_hidden,
        }

    def __post_init__(self):
        from .gate import gate_config

        object.__setattr__(self, "output_dir", _model_output_dir(self.output_dir, self.model))
        gate_config(**self.gate_options())  # raises on an unknown gate type, bonus or feature
        resolve_capacity(self.capacity)  # raises on a bad capacity or a missing allocation file
        if self.miss_loss not in ("all", "top_m"):
            raise ValueError(f"miss_loss must be 'all' or 'top_m', got {self.miss_loss!r}")
        if self.cache_init not in ("carry", "empty"):
            raise ValueError(f"cache_init must be 'carry' or 'empty', got {self.cache_init!r}")
        if self.kl_positions not in ("answer", "all"):
            raise ValueError(f"kl_positions must be 'answer' or 'all', got {self.kl_positions!r}")
        if self.mask_iterations < 1:
            raise ValueError("mask_iterations must be at least 1")


@dataclass(frozen=True)
class EvalConfig:
    """What a live evaluation actually used (`scripts/eval_gate.py`), recorded with its results."""

    model: str
    dataset: str
    split: str
    policy: str
    capacities: list
    method: str  # trained, original, beta<value> or bias_<statistic>_lam<value>
    gate: dict  # the gates' structure: from the checkpoint when there is one
    checkpoint: str | None
    beta: float | None
    bias_file: str | None
    bias_stat: str | None
    bias_lambda: float | None
    layer_sweep: str | None  # per-layer lambdas (sweep_bias_layers.py) reaching `cmr_target` in every layer
    cmr_target: float | None
    num_sequences: int
    new_tokens: int
    perplexity_sequences: int  # teacher-forced, with replayed cache masks; 0 skips it
    mask_iterations: int
    max_prompt_tokens: int
    max_answer_tokens: int
    device_map: str
    output_dir: str

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class BenchConfig:
    """What an offloading benchmark used (`scripts/bench_offload.py`), recorded with its results."""

    model: str
    dataset: str
    split: str
    mode: str  # offloaded (experts in CPU memory, real copies) or simulated (all experts on the GPU)
    capacity: int | list | str  # as given: an int, one per layer, or an allocation file
    policy: str
    scratch_slots: int
    method: str
    gate: dict | None  # None: the original routers, no gates attached
    checkpoint: str | None
    beta: float | None
    bias_file: str | None
    bias_stat: str | None
    bias_lambda: float | None
    layer_sweep: str | None  # per-layer lambdas (sweep_bias_layers.py) reaching `cmr_target` in every layer
    cmr_target: float | None
    num_sequences: int
    warmup: int
    new_tokens: int
    teacher: str | None
    max_prompt_tokens: int
    max_answer_tokens: int
    device: str
    output_dir: str
    decode_graphs: bool = False  # gates' decode steps as CUDA graphs (`attach_gate(..., decode_graphs=True)`)
    capacities: list | None = None  # the per-layer capacities `capacity` resolved to
    router_weights: str | None = None  # fine-tuned router weights loaded into the original routers (ReMoE)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def load_train_config(name_or_path: str | Path = "train_gate", **overrides) -> TrainConfig:
    """`TrainConfig` from a YAML file in `edgemoe/configs/` (or a path), with optional keyword overrides."""
    return _load(TrainConfig, name_or_path, overrides)
