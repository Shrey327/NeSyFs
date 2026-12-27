"""Curated model-card specifications. Serving limits can differ from native context."""
from dataclasses import asdict, dataclass
import json


@dataclass(frozen=True)
class ModelCard:
    name: str
    repo: str
    architecture: str
    parameters: float  # billions
    context: int
    attention: str = "GQA"
    active: int | None = None  # billions during decoding, where reported for sparse models
    effort: str | None = None
    note: str = ""


LOCAL_CARDS = {
    "mlx": ModelCard("Qwen3 1.7B", "Qwen/Qwen3-1.7B", "Dense", 1.7, 32768),
    "mlx_4b": ModelCard("Qwen3 4B", "Qwen/Qwen3-4B-Instruct-2507", "Dense", 4, 262144),
}
HF_CARDS = {
    "hf_qwen4_35b": ModelCard("Qwen4 35B A3B", "Qwen/Qwen4-35B-A3B", "MoE", 35, 1048576,
                              "Hybrid", 3, "none", "Excludes 20B n-gram embeddings and 2B multi-token prediction."),
    "hf_qwen38_27b": ModelCard("Qwen3.8 27B", "Qwen/Qwen3.8-27B", "Dense", 27, 262144, "Hybrid",
                               effort="none"),
    "hf_deepseek_flash": ModelCard("DeepSeek V4.1 Flash", "deepseek-ai/DeepSeek-V4.1-Flash", "MoE",
                                   552, 1048576, "CSA2", 16, "none",
                                   "8B active during prefill, 16B during decoding. Excludes 196B of Engram memory."),
    "hf_deepseek_pro": ModelCard("DeepSeek V4 Pro", "deepseek-ai/DeepSeek-V4-Pro-0813", "MoE",
                                 1600, 1048576, "CSA + HCA", 49, "none"),
    "hf_qwen38_24t": ModelCard("Qwen3.8 2.4T A95B", "Qwen/Qwen3.8-2.4T-A95B", "MoE", 2400,
                               262144, "Hybrid", 95, "low",
                               "Requires reasoning. Calls allow up to 4,096 output tokens and can cost more."),
    "hf_llama_8b": ModelCard("Llama 3.1 8B", "meta-llama/Llama-3.1-8B-Instruct", "Dense", 8, 131072),
    "hf_llama_70b": ModelCard("Llama 3.3 70B", "meta-llama/Llama-3.3-70B-Instruct", "Dense", 70, 131072),
    "hf_qwen_80b": ModelCard("Qwen3 Next 80B", "Qwen/Qwen3-Next-80B-A3B-Instruct",
                             "MoE", 80, 262144, "Hybrid", 3),
    "hf_qwen_235b": ModelCard("Qwen3 235B", "Qwen/Qwen3-235B-A22B-Instruct-2507",
                              "MoE", 235, 262144, "GQA", 22),
}
PROVIDERS = ("openai", *LOCAL_CARDS, *HF_CARDS)


def describe(option):
    provider = option["id"]
    card = LOCAL_CARDS.get(provider) or HF_CARDS.get(provider)
    runtime = "MLX · 4-bit" if provider in LOCAL_CARDS else "Hugging Face" if card else "OpenAI"
    return {**option, "runtime": runtime, "remote": provider not in LOCAL_CARDS,
            **(asdict(card) if card else {"name": option["model"], "architecture": "Undisclosed"})}


def _metrics(episodes):
    valid = [e for e in episodes if e.get("status") in ("completed", "budget_exhausted") and not e.get("error")]

    def average(values):
        if values and all(type(v) in (int, float) for v in values):
            return sum(values) / len(values)

    return {"wins": sum(e.get("success") is True for e in valid), "count": len(valid),
            "errors": len(episodes) - len(valid),
            "tokens": average([(e.get("tokens") or {}).get("total") for e in valid]),
            **{key: average([e.get(key) for e in valid])
               for key in ("elapsed_seconds", "invalid_actions", "decision_count", "planner_uses")}}


def matched_results(runs, methods):
    """Newest complete run per model under identical recorded controls. Input is newest first."""
    groups = {}
    controls = ("task_ids", "action_budget", "repeats", "seed", "settings", "source_sha256",
                "policy_temperature", "sample_temperature", "reflexion_budget_policy", "reflexion_trials",
                "graph_backend", "python_version")
    for run in runs:
        if (run.get("status") not in ("completed", "completed_with_errors")
                or run.get("cache_enabled") is not False or run.get("methods") != list(methods)
                or not all(run.get(key) for key in ("provider", "model", "run_id", "source_sha256", "settings"))
                or not isinstance(run.get("task_ids"), list) or not run["task_ids"]
                or type(run.get("repeats")) is not int or not 1 <= run["repeats"] <= 10):
            continue
        episodes = run.get("episodes")
        if not isinstance(episodes, list) or len(episodes) != len(methods) * len(run["task_ids"]) * run["repeats"]:
            continue
        try:
            expected = {(task, repeat, method) for task in run["task_ids"]
                        for repeat in range(1, run["repeats"] + 1) for method in methods}
            if {(e["task_id"], e["repeat"], e["method"]) for e in episodes} != expected:
                continue
            key = json.dumps([run.get(k) for k in controls], sort_keys=True)
            identity = (run["provider"], run["model"])
            group = groups.setdefault(key, {})
            if identity not in group:
                group[identity] = {
                    **{k: run.get(k) for k in ("provider", "model", "run_id", "created_at", "task_ids",
                                               "action_budget", "repeats", "settings", "graph_backend")},
                    "metrics": {m: _metrics([e for e in episodes if e["method"] == m]) for m in methods}}
        except (KeyError, TypeError, AttributeError):
            continue  # A malformed saved file should not prevent browsing the catalog.
    return [list(group.values()) for group in groups.values() if group]
