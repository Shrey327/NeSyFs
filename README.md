# NeSyFS

**When does an LLM agent need memory, reflection or planning?**

A kitchen agent opens a cupboard, sees an apple and moves on. Its next observation only describes the last action. Can it still find the apple, put it away and close both doors? NeSyFS lets you replay that kind of decision, compare six agent architectures and measure how changing the underlying model affects success, time and token use.

A compact Python implementation inspired by [NeSyFS](https://arxiv.org/abs/2607.28942v2) by Duo Xu and Faramarz Fekri. The agent maintains a session-scoped fact graph in memory or Neo4j, checks reactive actions through stepwise reflection, then falls back to particle-based planning when those actions are repeatedly rejected.

[Quickstart](#quickstart) · [Architecture](docs/architecture.md) · [Examples](examples/README.md) · [Configuration and reproduction](docs/reproduction.md) · [Paper reference](docs/paper.md)

![NeSyFS implementation flow: update and retrieve graph facts, propose and reflect on an action, use particle planning after repeated rejection, then execute one action and update memory.](docs/assets/architecture.svg)

## What is included

| Component | Implementation |
| --- | --- |
| **Structured memory** | Observation-to-fact extraction, stale-fact replacement and entity-based retrieval from an in-memory or Neo4j graph isolated by episode ID. |
| **Fast thinking** | A LangChain policy proposes one action from the task, current observation and retrieved facts. |
| **Stepwise reflection** | Accepts a proposal when at least 80% of reflection votes agree. Rejected proposals receive corrective feedback. |
| **Slow thinking** | A lightweight TSMC-style planner simulates candidate trajectories, weights binary progress and resamples particles. |
| **Environment boundary** | A small kitchen simulator, a manual CLI mode and an adapter protocol for custom environments. |

This is an independent implementation, not the paper authors' benchmark release. ALFWorld, WebShop and ScienceWorld integrations are not included. The kitchen demo exercises the action/observation loop; it does not reproduce the paper's benchmark results. See the [paper-to-code comparison](docs/paper.md#paper-to-code-map) for implementation differences.

## Quickstart

### 1. Install the locked environment

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python **3.14+**. The repository selects Python 3.14 through `.python-version`; uv can install it if needed.

```bash
git clone https://github.com/Shrey327/NeSyFs.git
cd NeSyFs
uv sync --locked
```

Try the deterministic environment walkthrough first. It uses scripted actions with **no API key or Neo4j server**:

```bash
uv run --locked python examples/kitchen_walkthrough.py
```

### 2. Try Studio without credentials

```bash
uv run --locked python showcase.py
```

Open [Studio](http://127.0.0.1:18765) and select **Start demo**. The agent takes the apple. Click **Run one step** to see a rejected proposal and the planner opening the fridge. One more step finishes the task. The tutorial uses scripted model responses with the real agent, planner, in-memory graph and kitchen simulator. It makes no inference requests and never contributes benchmark results.

![Scripted Studio demo showing reflection rejecting storage while the fridge is closed and the planner opening it first.](docs/assets/studio-demo.png)

### 3. Choose a model and graph

For a fresh installation, copy the template once. If you already have a local `.env`, edit it in place.

```bash
cp -n .env.example .env
```

- **Hugging Face** — Set `HF_TOKEN` to a token with permission to call [Inference Providers](https://huggingface.co/docs/inference-providers/en/tasks/chat-completion). The server sends chat requests to the HF router. The model catalog links each preset to its model card. A configured token does not verify account access, quota or current routing availability.
- **OpenAI** — Set `OPENAI_API_KEY` and choose `NESYFS_MODEL`.
- **Local MLX** — Start one of the local servers below. Neither remote key is needed.

The showcase reads `.env` at startup. Restart it after configuration changes. Browsing the catalog and setting up a comparison make no inference calls. Remote inference can incur charges and sends task text, observations and relevant memory to the chosen service.

For an ephemeral graph set `NESYFS_GRAPH=memory`. The showcase uses memory automatically when no Neo4j password is configured. The CLI and benchmark default to Neo4j. To persist facts, use `NESYFS_GRAPH=neo4j` and choose a `NEO4J_PASSWORD` of at least eight characters. Keep the default username `neo4j` for the bundled database.

For Neo4j with Docker Compose, start the local database with these commands. Skip this step in memory mode.

```bash
docker compose up -d
docker compose logs -f neo4j
```

Wait for the database to report that it has started, then press Ctrl+C to leave the log viewer. Neo4j Browser is available at <http://localhost:7474>. Both published ports are bound to localhost. If you already run Neo4j, skip Docker and set its connection details in `.env` instead.

### 4. Run a model-backed kitchen episode

Start the showcase as above. In **Episode mode**, choose a model, select **Start episode**, then **Run one step** or **Auto-run**. The studio shows the live pipeline stage, each proposal with its reflection votes, planner rollouts when used, the belief graph, and every model call with latency, tokens and KV-cache reuse (tap a call for its prompt and output). The kitchen drawing follows the simulator state. The showcase supports the apple-and-fridge task only. It binds to localhost and is intended for local use.

The showcase defaults to `gpt-6-luna`, one reflection vote and attempt, and one planner particle and rollout step to reduce cost. Explicit `NESYFS_*` settings in `.env` override these defaults; for example, `.env.example` selects `gpt-4.1-mini`. These reduced settings differ from the research-oriented defaults described below. Each live step can make multiple model calls, and model output and completion are not guaranteed. The event trace shows model-supplied rationale and observable system events, not hidden reasoning. Graph facts may include duplicates.

Stop the UI with Ctrl+C. Stop the database with `docker compose stop` (its data volume is retained). If port 18765 is busy, pass `--port 18766` and open that port instead.

### Compare configurations

Open the [Model catalog](http://127.0.0.1:18765/catalog.html). Search for a model, filter by runtime or architecture, then use **Selected only** to compare specifications. Select up to three models and choose **Set up comparison**. In the [Comparison lab](http://127.0.0.1:18765/evaluation.html), choose tasks, a repeat count and a decision budget. Review the episode count before starting.

![Model catalog comparing Qwen4, Qwen3.8 and DeepSeek by architecture, attention, backbone size, active parameters and context.](docs/assets/model-catalog.png)

For a first experiment, compare **Qwen4 35B A3B**, **Qwen3.8 27B** and **DeepSeek V4.1 Flash** on **Search for the apple** with one repeat. That schedules 18 episodes. Check whether agents that remember prior observations make fewer invalid moves, then compare their token use. One repeat only illustrates individual outcomes.

[See the measured hidden-apple comparison](docs/hf-hidden-apple.md) for all 18 model and architecture pairs, including errors and separate retry outcomes. [Download the episode metrics](docs/hf-hidden-apple.csv).

The lab runs models sequentially and saves a separate record for each. Cancelling stops the remaining queue. **Results by agent architecture** in the catalog compares the newest finished run per model with matching tasks, repeats, decision budget, seed, graph and agent settings, temperatures and recorded source hashes. It requires all six methods and disabled response caching. Errors are counted separately. Averages cover evaluable episodes only and missing usage stays blank. Open a model column for the underlying trace. Partial and legacy records remain in the lab.

Each task and repeat runs six configurations: reactive, history, ReAct-style, Reflexion-style, graph memory plus reflection, and full adaptive. They use the same model, initial observation, command rules, and total decision budget. Reflexion-style splits that budget across up to three fresh attempts and can use a generated lesson between attempts; the public feasible reference length determines how many attempts fit, so each can accommodate that reference when the budget allows. A rejected graph-only decision consumes one decision without an action. Each episode has fresh environment state and a unique graph session. ReAct-style and Reflexion-style are local prompt-based approximations, not reproductions of the published baselines.

Four complex scenarios add locked containers and keys, washing, multiple objects, and goals that require restoring doors or the tap. They expose the same initial observations and rules to every configuration; later observations report the action outcome rather than the entire state. Changes are deterministic effects of actions, not timed disturbances. The dashboard's reference lengths are feasible solutions, not proven optima; choose at least that many decisions. The showcase defaults to one planner particle and one rollout, which do not provide meaningful particle diversity. Set `NESYFS_PARTICLE_COUNT` and `NESYFS_PLANNING_HORIZON` in `.env` to larger values for planning experiments, and expect more model calls and latency.

**Local model on this Mac.** An existing MLX runtime and Qwen3-1.7B 4-bit model can be used without downloading weights. In a separate terminal start the loopback-only server:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/Documents/Stillroom/.venv/bin/mlx_lm.server \
  --model ~/Documents/stillroom-pr12-home/.models/assistant-qwen3-1.7b \
  --host 127.0.0.1 --port 18768 --allowed-origins http://127.0.0.1:18768 \
  --chat-template-args '{"enable_thinking":false}' --max-tokens 384 \
  --prompt-cache-size 16 --prompt-cache-bytes 1GB
```

Then start the showcase as above and choose **Local MLX · Qwen3 1.7B 4-bit** in Comparison Lab. This local option does not use the OpenAI key or fall back to OpenAI; either graph backend works. The paths refer to existing software and weights on this Mac, not files installed by this project. Model readiness only means the expected server and model were found. MLX does not enforce the JSON schema: the client validates responses and allows at most one correction for invalid JSON or schema output; a second invalid response stops the episode. The small model can still return incorrect facts or decisions. Local token counts are usage measurements, not API charges.

An optional, larger local model already on this Mac is **Qwen3-4B-Instruct-2507 4-bit**. To use it, run another local server and select the 4B option in the dashboard:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/Documents/Stillroom/.venv/bin/mlx_lm.server \
  --model ~/Documents/Stillroom/.models/writer-qwen3-4b \
  --host 127.0.0.1 --port 18771 --allowed-origins http://127.0.0.1:18771 \
  --chat-template-args '{"enable_thinking":false}' --max-tokens 384 \
  --prompt-cache-size 16 --prompt-cache-bytes 1GB
```

**Local inference load.** Comparison runs disable the client-side response memo so one configuration cannot reuse another's outputs or distort its token and timing measurements. The policy defaults to temperature 0; `NESYFS_POLICY_TEMPERATURE` changes policy sampling for all configurations, while `NESYFS_SAMPLE_TEMPERATURE` separately controls reflection and planner sampling. The server flags above bound its prefix KV cache. Re-observed facts update the existing graph fact instead of adding a duplicate. Local outputs are validated, and hidden-thinking tags are not displayed.

Each model runs all six configurations independently. Both servers expose only local endpoints and have basic development-server security; do not expose them to a network.

Success comes from the simulator's goal state; the dashboard also shows actions, invalid or no-op actions, planner uses, elapsed time, errors, and provider-reported token usage where available. Validated model responses and agent events appear as individual calls complete; this is not token streaming. Stop requests take effect after an in-flight model call completes and before the next action. Runs are written incrementally to the Git-ignored `results/` directory. A saved run that is no longer tracked by the server may be active elsewhere or interrupted. Previous runs used a shared response cache and some used unequal Reflexion budgets, so their timings, usage and comparisons may not be independent. Settings, run order, source hashes, and the planner seed are recorded, but remote model responses and timing may vary even with the same seed.

OpenAI and Hugging Face episodes can incur API charges; the MLX option uses the local model instead. Start with one task and one repeat; more tasks, repeats, decisions, or larger reflection/planning settings can greatly increase cost or local runtime. These scenarios are a small synthetic pilot, not ALFWorld, WebShop or ScienceWorld, and their results do not establish statistical significance or universal improvement. Paper-reported numbers remain separate in [the paper comparison](docs/paper.md).

For the terminal, `main.py` and `benchmark.py` accept the catalog provider IDs via `--provider`. Use `--help` for all options. The following example uses Hugging Face with an in-memory graph. Omit `--provider` in `main.py` for OpenAI.

```bash
NESYFS_GRAPH=memory uv run --locked --env-file .env python main.py --provider hf_qwen4_35b \
  --session-id "kitchen-$(date +%Y%m%d-%H%M%S)" \
  --task "Put the apple in the fridge" \
  --environment kitchen-demo \
  --max-steps 10
```

The CLI prints each chosen action, whether planning was used, the number of reflection attempts and the next observation. It stops when the kitchen reports completion or the step limit is reached. Actions are model-generated, so a successful run is not guaranteed.

Use a **fresh session ID for each independent episode**. Starting the kitchen again resets its state but does not clear old graph facts. In Neo4j mode the CLI verifies the database connection and creates uniqueness constraints on startup.

For manual interaction with an external environment, see [examples](examples/README.md#manual-environment). For connection errors, model configuration or cleanup, see [the run guide](docs/reproduction.md).

### Partial-observability benchmark

The paper's claim is about partial observability, so the earlier tasks (which show the whole kitchen in the first observation) cannot test it. Three **hidden** tasks keep the contents of a closed fridge or cupboard out of sight until the agent opens it, so every configuration has to search and remember what it found. They need 6, 9 and 11 reference steps. They and the settings below were fixed before any model was run on them.

[`benchmark.py`](benchmark.py) runs six configurations on them using the paper's reflection and particle counts: 5 reflection votes with 80% approval, 3 proposals before planning, 6 particles and 5 rollout steps. Votes and rollouts are sampled at temperature 0.7; policy temperature defaults to 0 but can be configured separately. These settings do not make this implementation a reproduction of the paper's experiments.

| Configuration | What it sees and does |
| --- | --- |
| Reactive | Last action and its result. |
| History | Every prior action and observation. |
| ReAct-style | History plus model-supplied rationales; a prompt-based approximation. |
| Reflexion-style | Up to 3 fresh attempts with model-written lessons, sharing the same total decision budget. |
| Graph + reflection | NeSyFS memory and reflection votes, no planner. |
| NeSyFS (full) | Graph memory, reflection votes and particle-planning fallback. |

```bash
uv run --locked --env-file .env python benchmark.py --provider mlx_4b --repeats 3 --budget 20
```

Results are saved under `results/` and appear in the Comparison lab. Episode-level errors (for example, invalid JSON twice) are reported separately; fatal service errors stop the run. With the local 4B model, a full run can take hours, mostly in the planner. Report every configuration's result, including errors and cases where NeSyFS does not win.

## How a step works

1. Extract relevant entities from the task and observation. Retrieve existing facts, update memory, then retrieve the current context.
2. Propose a reactive action. With the defaults, four of five reflection votes must approve it.
3. Retry with reflection feedback after rejection. After three rejected proposals, invoke the planner.
4. In the planner, simulate six particles for five rollout rounds. Reweight and resample after each round, then select the first action of a surviving trajectory.
5. Execute one action through the environment adapter. Update persistent memory from the actual outcome.

Hypothetical planner facts stay in memory and are never written to the persistent graph. Reflection is model judgment, not a safety guarantee; enforce action permissions in any real environment adapter.

## Repository guide

```text
showcase.py                   Local Studio, model catalog and lab server
web/                          Browser interface
main.py                       Episode CLI
src/nesyfs/
  catalog.py                  Model cards and matched results
  demo.py                     Scripted responses for Studio
  config.py                   Environment-backed settings
  environments.py             Local kitchen simulator
  knowledge_graph.py          In-memory and Neo4j fact storage and retrieval
  llm.py                      Policy and structured LLM tasks
  models.py                   Typed facts, predictions and step results
  planner.py                  TSMC-style particle planning
  service.py                  Step orchestration and environment protocol
examples/                     Scripted walkthrough and usage examples
tests/                        Offline unit tests
docs/                         Architecture, run guide and paper comparison
2607.28942v2.pdf               Bundled reference paper
```

## Development

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m compileall -q src main.py examples tests
```

Tests use fake model responses and a fake database driver. They check local behavior without making API calls or starting Neo4j. They are not live integration tests or benchmark evaluations. See [contribution guidance](CONTRIBUTING.md) before changing research behavior.

## Research reference

**Duo Xu and Faramarz Fekri.** *NeSyFS: A Neuro-symbolic Fast-Slow Thinking Framework for LLM Agent under Partial Observability.* arXiv:2607.28942v2, 2026.

[Versioned paper](https://arxiv.org/abs/2607.28942v2) · [Bundled PDF](2607.28942v2.pdf) · [BibTeX](docs/reference.bib) · [Paper-reported results and scope](docs/paper.md)

The documentation refers to **v2**, matching the bundled PDF. Paper results are attributed to the authors and are not measurements from this repository.

## License

No software license is currently specified. The bundled paper retains its original licensing terms; this change does not relicense it.
