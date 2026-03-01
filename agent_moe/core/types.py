"""Shared typed contracts for Agent-MoE modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import time


@dataclass(slots=True)
class ToolCall:
    """Structured record for a single tool invocation."""

    tool_name: str
    arguments: str
    output: str = ""
    success: bool = True
    latency_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MemoryItem:
    """Single memory item stored in the episodic buffer."""

    item_id: str
    content: str
    source: str
    importance: float = 0.5
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    ttl_seconds: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MemoryView:
    """Bounded snapshot of memory retrieved for the current step."""

    items: list[MemoryItem] = field(default_factory=list)
    summary: str = ""
    retrieved_ids: list[str] = field(default_factory=list)
    total_available: int = 0
    total_chars: int = 0
    budget_chars: int = 0
    compression_applied: bool = False
    cache_hit_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RouteDecision:
    """Router output for a single state embedding."""

    topk_indices: list[int]
    topk_probs: list[float]
    logits_full: list[float]
    probs_full: list[float]
    topk_expert_names: list[str] = field(default_factory=list)
    aux_loss: float | None = None
    noise_scale: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExpertOutput:
    """Structured output produced by an expert or the fuser."""

    expert_name: str
    final_answer: str
    scratchpad: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(slots=True)
class StepRecord:
    """Trajectory record for a single agent step."""

    step_index: int
    memory_view: MemoryView
    route_decision: RouteDecision | None = None
    expert_outputs: list[ExpertOutput] = field(default_factory=list)
    chosen_output: ExpertOutput | None = None
    reward: float | None = None
    done: bool = False
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AgentState:
    """Canonical agent state passed across core modules and experts."""

    query: str
    scratchpad: str = ""
    trajectory: list[StepRecord] = field(default_factory=list)
    memory: MemoryView = field(default_factory=MemoryView)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LLMMessage:
    """Single message passed to the LLM wrapper."""

    role: str
    content: str


@dataclass(slots=True)
class LLMResponse:
    """Normalized response returned by the LLM wrapper."""

    text: str
    model_name: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0
    estimated_cost: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchResult:
    """Normalized web search result."""

    title: str
    url: str
    snippet: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SandboxExecutionResult:
    """Normalized result from secure code execution."""

    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    duration_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvaluationSample:
    """Typed benchmark sample for evaluation and offline training."""

    sample_id: str
    dataset_name: str
    query: str
    answer: str
    context: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvaluationRecord:
    """Typed evaluation output for a single sample."""

    sample: EvaluationSample
    final_answer: str
    metric_name: str
    metric_value: float
    chosen_experts: list[str]
    route_probs: list[float]
    cost_proxy: float
    memory_stats: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EngineRunResult:
    """Structured output from a full engine execution."""

    task_id: str
    final_output: ExpertOutput
    final_state: AgentState
    total_cost_proxy: float
    terminated_at_step: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CounterfactualExpertResult:
    """Offline score for an expert on a benchmark sample."""

    expert_name: str
    output: ExpertOutput
    correctness_metric: float
    reward: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RouterConfig:
    """Config for the noisy Top-K router."""

    embedding_dim: int = 384
    top_k: int = 1
    noise_std_init: float = 0.25
    load_balance_alpha: float = 0.01
    entropy_alpha: float = 0.001
    temperature: float = 1.0


@dataclass(slots=True)
class EmbedderConfig:
    """Config for the state embedder."""

    backend: str = "sentence-transformers"
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"
    cache_dir: str = ".agent_moe/cache/embeddings"
    max_state_chars: int = 6000
    max_trajectory_steps: int = 4
    max_memory_items: int = 8
    fallback_hash_dim: int = 384


@dataclass(slots=True)
class MemoryConfig:
    """Config for Plan A memory."""

    mem_topk: int = 5
    episodic_capacity: int = 64
    item_char_budget: int = 512
    total_char_budget: int = 4096
    summary_char_budget: int = 1024
    compression_trigger_chars: int = 3000
    compression_interval: int = 2
    dedup: bool = True
    ttl_seconds: int | None = None
    reset_each_task: bool = True
    cache_dir: str = ".agent_moe/cache/tools"


@dataclass(slots=True)
class LLMConfig:
    """Config for the unified LLM wrapper."""

    provider: str = "openai"
    model_name: str = "gpt-5-mini"
    api_key_env: str = "OPENAI_API_KEY"
    api_base: str | None = None
    temperature: float = 0.2
    max_tokens: int = 512
    timeout_seconds: float = 60.0
    allow_mock_fallback: bool = True


@dataclass(slots=True)
class SearchConfig:
    """Config for optional web search."""

    enabled: bool = False
    provider: str = "stub"
    top_k: int = 5
    timeout_seconds: float = 10.0
    cache_dir: str = ".agent_moe/cache/search"


@dataclass(slots=True)
class SandboxConfig:
    """Config for secure code execution."""

    enabled: bool = True
    python_bin: str = "python3"
    timeout_seconds: float = 5.0
    max_output_chars: int = 4000
    working_dir: str = ".agent_moe/sandbox"


@dataclass(slots=True)
class ExpertConfig:
    """Config for expert pool registration."""

    expert_names: list[str] = field(
        default_factory=lambda: [
            "cot",
            "debate",
            "react",
            "reflexion",
            "websearch",
            "codetesting",
            "early_exit",
            "ensemble",
        ]
    )


@dataclass(slots=True)
class TrainingConfig:
    """Config for router training."""

    algorithm: str = "offline_supervised"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 8
    epochs: int = 1
    lambda_cost: float = 0.01
    mu_verbosity: float = 0.002
    early_exit_bonus: float = 0.05
    use_soft_labels: bool = True
    max_offline_experts: int | None = None


@dataclass(slots=True)
class EvalConfig:
    """Config for benchmark evaluation."""

    datasets: list[str] = field(default_factory=lambda: ["gsm8k", "hotpotqa"])
    split: str = "test"
    limit: int = 10
    concurrency: int = 4
    benchmark_mode: bool = True
    cache_path: str = ".agent_moe/eval_cache.jsonl"


@dataclass(slots=True)
class EngineConfig:
    """Top-level engine configuration."""

    seed: int = 7
    max_steps: int = 3
    stop_on_final: bool = True
    router: RouterConfig = field(default_factory=RouterConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    experts: ExpertConfig = field(default_factory=ExpertConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
