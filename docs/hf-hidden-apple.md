# Finding a hidden apple with three models and six agent architectures

**27 December 2026** · [Episode data (CSV)](hf-hidden-apple.csv) · [Evaluated code](https://github.com/Shrey327/NeSyFs/tree/e6acb30cbb6bede74fddd394c96e08b43aac89da)

The agent must find an apple hidden inside a closed cupboard, put it in the fridge and close both doors. The initial observation hides both containers’ contents. Each subsequent observation reports the outcome of the last action. The simulator checks the final state.

## Primary results

Each cell shows the outcome and the number of decisions used out of 14. A budget exhaustion means the goal was still unmet. An error means evaluation stopped early, so the episode has no success score.

| Architecture | Qwen4 35B A3B | Qwen3.8 27B | DeepSeek V4.1 Flash |
| --- | --- | --- | --- |
| Reactive | Budget exhausted · 14 | ValidationError · 2 | Budget exhausted · 14 |
| History | Solved · 9 | Solved · 6 | Budget exhausted · 14 |
| ReAct-style | Solved · 9 | Solved · 6 | Solved · 6 |
| Reflexion-style | Solved · 13 | Solved · 6 | Solved · 14 |
| Graph + reflection | Solved · 9 | ValueError · 3 | Budget exhausted · 14 |
| NeSyFS (full) | Solved · 6 | Budget exhausted · 14 | Budget exhausted · 14 |

## What happened

**ReAct-style and Reflexion-style solved the task with all three models.** Across the three episodes, ReAct-style used 21 decisions, 17,519 tokens and 16.2 seconds. Reflexion-style used 33 decisions, 21,936 tokens and 28.6 seconds. Both Qwen4 and DeepSeek needed the second Reflexion-style trial.

**The planner’s role varied by model.** With Qwen4, full NeSyFS opened the cupboard and later stored the apple on planner-selected actions. It finished in six decisions with zero invalid actions. Graph + reflection used nine decisions on the same model. Qwen3.8 invoked the planner ten times without finishing. DeepSeek never triggered the planner.

**Valid actions can still form a loop.** DeepSeek with History, Graph + reflection and full NeSyFS put the apple away and closed the fridge, then repeatedly reopened it instead of closing the cupboard. All three used 14 decisions with zero invalid actions. ReAct-style closed both doors in six decisions.

Across the 18 primary episodes, 10 reached the goal, six exhausted the budget and two stopped on errors. The primary episodes used 435 calls and 268,299 tokens. The two retries added 80 calls and 46,440 tokens. The catalog omits errored episodes from averages, while the data below includes their recorded usage.

## Episode measurements

Time includes model calls and local processing. Tokens are the provider-reported input and output counts combined, including calls before an error. Different model tokenizers and variable provider latency limit direct comparisons. Token counts are not billing estimates.

| Model | Agent | Outcome | Decisions | Invalid actions | Planner uses | Calls | Tokens | Time (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B A3B | Reactive | Budget exhausted | 14 | 13 | 0 | 14 | 6,620 | 9.72 |
| Qwen4 35B A3B | History | Solved | 9 | 1 | 0 | 9 | 5,570 | 6.18 |
| Qwen4 35B A3B | ReAct-style | Solved | 9 | 1 | 0 | 9 | 8,171 | 6.64 |
| Qwen4 35B A3B | Reflexion-style | Solved | 13 | 1 | 0 | 14 | 9,338 | 11.39 |
| Qwen4 35B A3B | Graph + reflection | Solved | 9 | 0 | 0 | 42 | 29,535 | 34.41 |
| Qwen4 35B A3B | NeSyFS (full) | Solved | 6 | 0 | 2 | 36 | 22,662 | 26.73 |
| Qwen3.8 27B | Reactive | ValidationError | 2 | 0 | 0 | 4 | 1,860 | 3.14 |
| Qwen3.8 27B | History | Solved | 6 | 0 | 0 | 7 | 4,030 | 4.06 |
| Qwen3.8 27B | ReAct-style | Solved | 6 | 0 | 0 | 6 | 4,669 | 3.80 |
| Qwen3.8 27B | Reflexion-style | Solved | 6 | 0 | 0 | 6 | 3,483 | 3.69 |
| Qwen3.8 27B | Graph + reflection | ValueError | 3 | 0 | 0 | 14 | 8,847 | 9.72 |
| Qwen3.8 27B | NeSyFS (full) | Budget exhausted | 14 | 7 | 10 | 85 | 45,688 | 66.57 |
| DeepSeek V4.1 Flash | Reactive | Budget exhausted | 14 | 4 | 0 | 14 | 6,185 | 10.08 |
| DeepSeek V4.1 Flash | History | Budget exhausted | 14 | 0 | 0 | 14 | 8,686 | 10.69 |
| DeepSeek V4.1 Flash | ReAct-style | Solved | 6 | 0 | 0 | 6 | 4,679 | 5.72 |
| DeepSeek V4.1 Flash | Reflexion-style | Solved | 14 | 1 | 0 | 15 | 9,115 | 13.48 |
| DeepSeek V4.1 Flash | Graph + reflection | Budget exhausted | 14 | 0 | 0 | 70 | 44,085 | 62.52 |
| DeepSeek V4.1 Flash | NeSyFS (full) | Budget exhausted | 14 | 0 | 0 | 70 | 45,076 | 59.80 |

## Separate retries

Only configurations that stopped with a technical error were eligible for one fresh attempt under the same settings. These rows are separate from the primary results. An earlier interrupted Qwen3.8 batch had no finished episodes and is excluded throughout. Inference during that interruption may still count toward account usage.

| Model | Agent | Outcome | Decisions | Invalid actions | Planner uses | Calls | Tokens | Time (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 27B | Reactive | ValueError | 14 | 3 | 0 | 15 | 7,371 | 12.11 |
| Qwen3.8 27B | Graph + reflection | Budget exhausted | 14 | 1 | 0 | 65 | 39,069 | 45.64 |

## Protocol and limits

- One run per model with one episode per architecture on `hidden_apple_search`. The six-step reference is a feasible solution. All recorded actions were replayed against fresh simulator instances to check outcomes.
- The HF router served the repository IDs listed in the CSV. Requests used zero policy and sample temperatures, reasoning effort set to `none`, a 768-token output cap, local schema validation and at most one correction per model call. Client response caching was off.
- The planner seed was 42. The graph ran in memory with a retrieval limit of 100 facts. The lab used one proposal, one reflection vote, one particle and a one-step planning horizon. This tests fallback behavior without particle diversity.
- Reflexion-style shared the 14 decisions across two seven-decision trials. Graph + reflection spent a decision on a rejected proposal even when it took no action.
- These are individual observations on one synthetic task. They cannot establish a model ranking or reproduce the paper’s benchmarks. Router behavior can vary between calls. The CSV contains run IDs for local trace lookup. Raw traces and credentials are excluded.
