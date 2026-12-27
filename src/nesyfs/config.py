from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from nesyfs.catalog import HF_CARDS, PROVIDERS, describe


MLX_MODEL = str(Path.home() / "Documents/stillroom-pr12-home/.models/assistant-qwen3-1.7b")
MLX_BASE_URL = "http://127.0.0.1:18768/v1"
MLX_4B_MODEL = str(Path.home() / "Documents/Stillroom/.models/writer-qwen3-4b")
MLX_4B_BASE_URL = "http://127.0.0.1:18771/v1"
MLX_PROVIDERS = {
    "mlx": (MLX_MODEL, MLX_BASE_URL, "Local MLX · Qwen3 1.7B 4-bit"),
    "mlx_4b": (MLX_4B_MODEL, MLX_4B_BASE_URL, "Local MLX · Qwen3 4B 4-bit"),
}


def provider_options() -> list[dict]:
    """Check configuration and the fixed local server without running inference."""
    configured = bool(os.getenv("HF_TOKEN", "").strip())
    options = [
        {"id": provider, "label": f"Hugging Face · {card.name}", "model": card.repo,
         "ready": configured,
         "detail": ("Token configured. Access and model availability are unverified."
                    if configured else "Set HF_TOKEN in .env and restart the showcase.")}
        for provider, card in HF_CARDS.items()
    ]
    options += [
        {"id": "openai", "label": "OpenAI", "model": os.getenv("NESYFS_MODEL", "gpt-4.1-mini"),
         "ready": bool(os.getenv("OPENAI_API_KEY")),
         "detail": "Remote API calls may incur charges."},
    ]
    opener = build_opener(ProxyHandler({}))
    for provider, (model, base_url, label) in MLX_PROVIDERS.items():
        local_ready = False
        try:
            with opener.open(f"{base_url}/models", timeout=1) as response:
                payload = json.loads(response.read(1_000_001))
            local_ready = any(item.get("id") == model for item in payload.get("data", []))
        except (URLError, OSError, ValueError, TypeError, AttributeError):
            pass
        options.append({"id": provider, "label": label, "model": model, "ready": local_ready,
                        "detail": ("Local server has the expected model; structured output is not guaranteed."
                                   if local_ready else "Start the local MLX server with the expected model; no cloud fallback.")})
    return [describe(option) for option in options]


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = field(repr=False)
    model: str
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str = field(repr=False)
    reflection_limit: int = 3
    reflection_samples: int = 5
    particle_count: int = 6
    planning_horizon: int = 5
    retrieval_limit: int = 100
    provider: str = "openai"
    sample_temperature: float = 0.0
    policy_temperature: float = 0.0
    hf_token: str = field(default="", repr=False)
    graph_backend: str = "neo4j"

    @property
    def api_key(self):
        return self.hf_token if self.provider in HF_CARDS else self.openai_api_key

    @classmethod
    def from_env(cls, provider: str = "openai") -> "Settings":
        if provider not in PROVIDERS:
            raise ValueError("Unsupported model provider")
        def required(name: str) -> str:
            value = os.getenv(name)
            if not value or not value.strip():
                raise ValueError(f"Missing required environment variable: {name}")
            return value

        backend = os.getenv("NESYFS_GRAPH", "neo4j")
        if backend not in ("neo4j", "memory"):
            raise ValueError("NESYFS_GRAPH must be neo4j or memory")
        if provider in HF_CARDS:
            model = HF_CARDS[provider].repo
        elif provider in MLX_PROVIDERS:
            model = MLX_PROVIDERS[provider][0]
        else:
            model = os.getenv("NESYFS_MODEL", "gpt-4.1-mini")
        settings = cls(
            openai_api_key=required("OPENAI_API_KEY") if provider == "openai" else "",
            model=model,
            hf_token=required("HF_TOKEN").strip() if provider in HF_CARDS else "",
            graph_backend=backend,
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_username=os.getenv("NEO4J_USERNAME", "neo4j"),
            neo4j_password=required("NEO4J_PASSWORD") if backend == "neo4j" else "",
            reflection_limit=int(os.getenv("NESYFS_REFLECTION_LIMIT", "3")),
            reflection_samples=int(os.getenv("NESYFS_REFLECTION_SAMPLES", "5")),
            particle_count=int(os.getenv("NESYFS_PARTICLE_COUNT", "6")),
            planning_horizon=int(os.getenv("NESYFS_PLANNING_HORIZON", "5")),
            retrieval_limit=int(os.getenv("NESYFS_RETRIEVAL_LIMIT", "100")),
            provider=provider,
            sample_temperature=float(os.getenv("NESYFS_SAMPLE_TEMPERATURE", "0")),
            policy_temperature=float(os.getenv("NESYFS_POLICY_TEMPERATURE", "0")),
        )
        if min(settings.reflection_limit, settings.reflection_samples, settings.particle_count,
               settings.planning_horizon, settings.retrieval_limit) < 1:
            raise ValueError("NeSyFS limits must all be positive integers")
        if not 0 <= settings.sample_temperature <= 2:
            raise ValueError("NESYFS_SAMPLE_TEMPERATURE must be between 0 and 2")
        if not 0 <= settings.policy_temperature <= 2:
            raise ValueError("NESYFS_POLICY_TEMPERATURE must be between 0 and 2")
        return settings
