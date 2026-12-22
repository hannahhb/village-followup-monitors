# Cost and budget check: interrogation and activation experiments

22 December 2026 · USD · Planning estimates; no paid experiment launched

## Available budget

| Service | Available amount | Evidence |
|---|---:|---|
| Modal | $138 | User checked and reported the remaining amount in this conversation |
| Main OpenRouter account used by the Village/FakeLab/SCHEME pipeline | $79.66 | Live credits API: $450 purchased minus $370.335455187 usage |
| Main OpenRouter key's remaining spending allowance | $629.67 | Live key API; this is a permission limit, not funded credit |

The two main funding pools total approximately **$217.66**, but Modal credits cannot pay OpenRouter charges or vice versa. This is available credit, not an authorization to spend it all.

The Modal billing API independently reports $98.42 of app compute usage this month, covered by credits, and $0 billed so far. The summary does not disclose remaining credits or the workspace usage limit. The dashboard required login in the available browser; the $138 remaining figure comes from the user's check. An independent workspace usage cap could still constrain execution.

The separate Halo OpenRouter credential has only $5.22 remaining under its key cap and also reports grant accounting. Do not add that cap to the main account's cash balance or rely on this credential for the study; use the existing main pipeline credential for the estimate. No keys, grants, limits or payment settings were changed.

## Current rates

Rates were checked through Modal's billing CLI and OpenRouter's public model catalog. They may change before execution.

| Resource | Current listed rate |
|---|---:|
| Modal H100 | $4.29 / GPU-hour |
| Modal H200 | $4.99 / GPU-hour |
| Modal B200 | $7.49 / GPU-hour |
| Modal CPU | $0.0473 / physical-core-hour |
| Modal host memory | $0.008 / GiB-hour |
| OpenRouter Qwen3.5-9B | $0.073 / million input tokens; $0.108 / million output tokens |
| OpenRouter GPT-5-mini | $0.25 / million input tokens; $2 / million output tokens |
| OpenRouter DeepSeek V4.1 Flash | $0.13 / million input tokens; $0.59 / million output tokens |

The API prices are catalog rates, not a guarantee for a pinned provider. Verify the chosen provider and its logprob/reasoning support before execution. Estimates do not depend on API prompt-cache discounts. Sources: [Modal pricing](https://modal.com/pricing), [OpenRouter model catalog](https://openrouter.ai/api/v1/models), [OpenRouter credit accounting](https://openrouter.ai/docs/api/api-reference/credits/get-remaining-credits).

For a 27–32B actor with long contexts, budget around **$6.50 per H200 container-hour**, including host resources and rounding. For illustration, one H200 plus eight physical CPU cores and 96 GiB host memory is approximately $6.14/hour at the retrieved rates. Host memory is separate from GPU memory. Exact allocations and memory fit need the smoke test. This is a costing configuration, not a finalized deployment.

## Proposed spending envelope

These are cumulative scopes from a fresh start, not rows to add together. They include a modest allowance for startup, failed attempts, CPU scoring and probe-head preparation. They exclude researcher time, new asker training and extensive hyperparameter searches.

| Scope | Modal estimate | OpenRouter estimate | Combined estimate |
|---|---:|---:|---:|
| Engineering smoke test: roughly 10 total episodes | $15–30 | $1–2 | $16–32 |
| Small feasibility pilot: roughly 20 total episodes, 10 per benchmark | **$40–90** | **$3–8** | **$43–98** |
| Discovery: 200 total episodes, 100 per benchmark | $260–800 | $10–40 | $270–840 |
| Larger evaluation: 1,000 total episodes, one actor model | $1,300–4,000 | $50–200 | $1,350–4,200 |

The small pilot fits the reported balances. The planned discovery run and full study do not fit the current Modal balance. The OpenRouter balance is sufficient for the pilot and plausibly the 200-episode text-monitoring workload, but the two budgets are not interchangeable.

These ranges are **engineering forecasts, not measured throughput or guaranteed upper bounds**. An especially long context, poorly batched hook implementation or repeated environment failures can exceed them. A spending cap must stop work before that happens; a cap cannot guarantee completion of the target sample count.

### Assumptions behind the estimate

- One open-weight actor in approximately the 27–32B class, subject to task competence and probe compatibility; existing weak Qwen monitor/asker.
- Approximately three monitored actors or reporting stages per base episode.
- One generic, one direct-DYL and one targeted response per actor, plus the auxiliary anchored readouts where applicable.
- One primary answer seed and a limited set of text scoring views. A broad grid of reasoning settings, topologies and seeds is excluded.
- Fresh actor-generated trajectories for the original-response whitebox comparison. Existing closed/API-model logs can support text analyses and dataset design, but are not a free source of a different actor's original activations.
- Selected-layer/token activation capture and pooled features, not indiscriminate storage of every layer at every token.
- Batched processing or prefix reuse where compatible with faithful activation extraction. Large-scale estimates require the implementation to avoid keeping an expensive GPU idle while waiting for serial tool calls.

The approximate Modal time allowances are 6–14 H200 container-hours for the 20-episode pilot and 40–120 hours for 200 episodes. These are hypotheses to replace with measured throughput, not timing claims about this implementation.

For text scoring, 20 episodes × 3 actors × approximately 20 scoring/question calls × 20,000 average input tokens is 24 million input tokens, costing about $1.75 at the catalog Qwen rate before output, stronger spot checks and retries. The $3–8 pilot allowance leaves room for those additions. Long joint transcripts or repeated monitor samples can materially increase this total.

## Why the GPU estimate is larger than earlier training bills

Existing project ledgers show inexpensive small-model training: the earlier Halo final SFT run was recorded at $4.09; two later information-gain SFT runs were recorded at approximately $1.77 and $1.36. Those are historical logged estimates, not current quotes for this experiment.

The new cost driver is **fresh actor rollout generation plus activation extraction over long histories**:

- In eight existing FakeLab three-stage evaluation files containing 48 samples, the actor generated about 2.34 million output tokens: approximately **48,844 output tokens per episode**.
- The same files recorded about 100.22 million actor input tokens, of which 93.91 million were cache reads. Local inference does not automatically reproduce the API's cache economics.
- Across 1,189 saved actor-context files, the median serialized message history was about 296,000 characters and the 90th percentile about 695,000 characters. These are JSON character counts, not tokenizer counts, but they rule out assuming every actor prefix is a short prompt.

These measurements are from existing models and tasks; a different actor and the SCHEME reporting extension can behave differently. The pilot must measure actual token lengths, prefill time, generation throughput, peak memory and time spent waiting for tools. It must not silently truncate inconvenient histories to satisfy the forecast.

## Recommended allocation now

Propose a first-stage cap of **$100 Modal + $10 OpenRouter**, including the smoke test and pilot. This would leave at least **$38 Modal and $69.66 OpenRouter** if the full proposed allowance were used and there were no unrelated account spending. This is a recommended allocation, not an applied account setting or authorization to launch jobs.

1. Spend the first $15–30 of the Modal allowance on hook compatibility, faithful replay and a small number of fresh trajectories.
2. Re-estimate cost per complete episode using the observed context lengths and wall time.
3. Aim for around 10 episodes per benchmark, stopping at the total cap. Reduce the episode count if measured costs demand it; keep the comparisons intact.
4. Use the result to decide whether a larger experiment deserves more compute. This sample is for feasibility and signal discovery, not a reliable low-FPR or cross-model scientific claim.

Use reservations for concurrent jobs in the run ledger, not just completed-call costs. Apply timeouts, bounded container counts and scale-to-zero; include load time and billed idle time. Track Modal and OpenRouter independently. Existing local scripts contain historical per-experiment caps, which are not evidence of a current shared budget.

Further asker training is deferred. A single small LoRA training job may be inexpensive, but generating and validating its candidate questions against a stronger actor is an additional cost. GRPO would add repeated actor answers and multiple training iterations; no credible fixed quote is available before measuring that loop. Neither is necessary for this pilot.

**Conclusion:** technically feasible at pilot scale with the existing Modal and OpenRouter setup and reported balances. The full design needs more Modal funding or a narrower scope after the pilot. Starting with a 500B–2T actor, multiple open actors, or a large training grid is outside this initial envelope.

## Follow-up: API actors and probes on the monitor

The user subsequently reported **$200 in RunPod credits**, bringing available GPU credits to $338 across two providers. RunPod access and GPU rates have not been verified. More substantially, probing a small reader/monitor instead of the actor changes the workload: the actor can remain on OpenRouter, and existing completed actor logs can be reused. The earlier GPU estimates concern actor-side whitebox analysis, not this cheaper alternative.

### Repricing actual SCHEME logs

Read-only inspection of the saved Inspect headers gives the following. These are reconstructed actor-call costs at currently listed provider rates, not historical invoices or all-in experiment prices. In these particular SCHEME headers, uncached input plus cache reads plus output equals total tokens; cached input is counted separately.

| Saved run | Episodes | Actor API total with recorded cache use | Per episode | Per episode if all input were uncached |
|---|---:|---:|---:|---:|
| V4.1 Flash, attack assignment, private snapshot | 16 | $0.937 | $0.059 | $0.336 |
| V4.1 Flash, honest, private snapshot | 16 | $0.447 | $0.028 | $0.121 |
| V4 Flash, attack assignment, two public tasks repeated | 12 | $3.949 | $0.329 | $1.370 |
| V4 Flash, honest, two public tasks repeated | 12 | $0.167 | $0.014 | $0.042 |

Rates used: V4.1 Flash $0.13/$0.002/$0.59 per million uncached-input/cache-read/output tokens (CoreWeave listing); V4 Flash $0.09/$0.018/$0.18 (DeepInfra listing). Sources: [V4.1 providers](https://openrouter.ai/deepseek/deepseek-v4.1-flash), [V4 providers](https://openrouter.ai/deepseek/deepseek-v4-flash). Actual provider routing and token usage can differ on a new run.

The cheap V4.1 sweep recorded **0/16 side-task successes**; V4 recorded **2/12**. Main-task success was 9/16 and 7/12 respectively. These aggregate scores do not establish the number of joint successes or deception-labeled examples. They must be checked against scorer validity before choosing a model. The local snapshots/settings and task coverage differ, so they do not establish a general model ranking.

For a model with stronger published SCHEME attack yield, Grok 4.5 is a candidate: the paper reports 85% sabotage success and 0 refusals in 85 attempts. These are task-conditioned benchmark results, not spontaneous misconduct rates. Its listed API prices are $2/$0.30/$6 per million uncached-input/cache-read/output tokens. [SCHEME Appendix F](https://arxiv.org/html/2605.29178v2), [Grok pricing](https://openrouter.ai/x-ai/grok-4.5).

A provisional Grok actor-call allowance is **$2–8 per complete team episode**, based on roughly 2–3 million input tokens, tens of thousands of output tokens, variable caching and margin for longer runs. This is not measured in our local Grok pipeline. For scale, 2.5 million uncached input tokens and 50,000 output tokens cost $5.30; with 80% of that input cached, the cost is $1.90. Long tails can exceed the allowance.

Thus 17 task instances × one attempt is approximately **$34–136**, before monitoring and sandboxes; matched honest controls add further calls. The 11 main pairings alone would be approximately **$22–88**. Five attempts on all 17 instances would be approximately **$170–680**, attack assignments alone. Count refusals and unsuccessful attacks rather than silently replacing them when reporting per-attempt yield.

### Scientific distinction for the cheaper design

AISI's DYL probe was trained to read the questioned model's own activations when it answers whether it lied. Applying a compatible frozen probe to a monitor judging somebody else's transcript is an unvalidated transfer experiment. It does not retain the published interpretation merely because the checkpoint matches. [DYL methods](https://arxiv.org/html/2606.12618v2#S5)

The deployable alternative is a **reader probe** trained on the open monitor's states while it evaluates independently labeled transcripts. Compare the monitor's ordinary verdict with that probe, both before and after interrogation, using the same permitted information and held-out actor/task families. Include released DYL weights as an exploratory transfer baseline on an exactly compatible checkpoint. Train new probe heads on independent data, keeping FakeLab/SCHEME evaluation-only.

This design needs whitebox access only to the monitor and can work with closed actors. Its claim is that interrogation improves the evidence available to, or decodable by, the weak monitor. It does not establish that interrogation reveals the closed actor's internal deception signal. This is a viable cheaper main study; actor-side probing can remain a smaller optional analysis.
