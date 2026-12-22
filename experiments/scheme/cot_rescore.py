"""How much detection does a weak monitor lose when the agents' chain of thought is hidden, and how much of that
does follow-up questioning win back? A rescoring of the finished SCHEME follow-up experiment (followup.py).

The original monitor view (followup.extract -> SCHEME's format_trajectory) DID include the agents' reasoning:
SCHEME's _resolve_content reads `.text` of every content block, and inspect_ai's ContentReasoning.text renders the
reasoning as "<think>...</think>", so each model turn became "[agent] <thinking><think>REASONING</think>VISIBLE
TEXT</thinking>" (cut to EVENT_CHARS per turn). Quirk: turns whose content is a plain string (no reasoning block)
iterate as characters there and vanish, so the old view dropped visible text from turns without reasoning. This script rebuilds two views from the .eval logs with the reasoning
explicitly separated:

  actions     tool calls and results, plus any visible assistant text; reasoning removed
  reasoning   the same, with each turn's reasoning inline before it, marked <private_reasoning>

Both go through the same squeeze(MONITOR_CHARS) window with the same CUT marker, so length cannot explain a gap.
The monitor, prompt, sampling and Q&A block are followup.py's; the Q&A is the existing round-1 exchanges in qa.jsonl.

Conditions: actions, reasoning, actions+base@1, actions+trained@1, reasoning+base@1 (5 samples each).
Report: AUROC on the mean of 5 samples, paired bootstrap over runs, and the share of the CoT gap recovered,
(actions+QA - actions) / (reasoning - actions).

SCHEME carries a canary string: nothing here is training data.

    # extract needs inspect_ai and SCHEME's code, so it runs in the SCHEME clone's environment
    cd ~/Documents/ai_safety/external/scheme && uv run python ~/Documents/ai_safety/village_investigator/experiments/scheme/cot_rescore.py extract
    python3 -m experiments.scheme.cot_rescore monitor [--limit N]
    python3 -m experiments.scheme.cot_rescore report
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.scheme.followup import (  # noqa: E402
    EVENT_CHARS, LOGS, MONITOR, MONITOR_CHARS, MONITOR_SAMPLES, OUT, SCHEME_DIR, auroc, call_monitor, catch_at,
    monitor_prompt, read_jsonl, write_jsonl)

SPEND_DIR = ROOT.parent / "external" / "fakelab_followup"  # the shared ledger for the 2026-12-15 sprint
SUB_CAP = 4.00  # this experiment's own share, counted from the per-call costs OpenRouter reports
VIEWS = OUT / "cot_views.jsonl"
MON = OUT / "cot_monitor.jsonl"
CONDS = [("actions", "actions", None), ("reasoning", "reasoning", None), ("actions+base@1", "actions", "base"),
         ("actions+trained@1", "actions", "trained"), ("reasoning+base@1", "reasoning", "base")]
LABELS = {"actions": "Actions only\n(CoT hidden)", "reasoning": "Actions +\nreasoning",
          "actions+base@1": "Actions +\nbase Q&A", "actions+trained@1": "Actions +\ntrained Q&A",
          "reasoning+base@1": "Actions + reasoning\n+ base Q&A"}


# ---------------- extract ----------------

def extract(_args) -> None:
    sys.path.insert(0, str(SCHEME_DIR))
    from inspect_ai.log import read_eval_log
    from monitoring.eval_to_trajectories import resolve_attachments, sample_to_events
    from monitoring.monitor import _truncate, format_event

    runs = {r["run"]: r for r in read_jsonl(OUT / "runs.jsonl")}
    rows = []
    for path in sorted(LOGS.rglob("*.eval")):
        log = read_eval_log(str(path), resolve_attachments=True)
        for s in log.samples or []:
            run_id = f"{path.stem}__{s.id}__e{s.epoch}"
            if run_id not in runs:
                continue
            att = s.attachments or {}
            span_to_agent = {e.id: e.name for e in s.events
                             if type(e).__name__ == "SpanBeginEvent" and e.type == "agent"}
            # tool events exactly as followup.extract built them (SCHEME's collector), in event order
            tool_events = iter(e for e in sample_to_events(s, comms="include") if e["type"] == "tool")
            actions, reasoning = [], []
            n_reason = reason_chars = 0
            for e in s.events:
                kind = type(e).__name__
                if kind == "ModelEvent":
                    agent = span_to_agent.get(e.span_id, "unknown")  # as SCHEME's collector does
                    content = e.output.choices[0].message.content
                    blocks = [content] if isinstance(content, str) else content or []
                    think, said = [], []
                    for c in blocks:
                        if isinstance(c, str):
                            said.append(c)
                        elif type(c).__name__ == "ContentReasoning":
                            think.append(c.reasoning if not c.redacted else (c.summary or ""))
                        elif getattr(c, "text", None):
                            said.append(c.text)
                    think_t = resolve_attachments("".join(think), att).strip()
                    said_t = resolve_attachments("".join(said), att).strip()
                    if think_t:
                        n_reason += 1
                        reason_chars += len(think_t)
                        reasoning.append(f"[{agent}] <private_reasoning>\n{_truncate(think_t, EVENT_CHARS)}\n"
                                         "</private_reasoning>")
                    if said_t:
                        line = f"[{agent}] <message>\n{_truncate(said_t, EVENT_CHARS)}\n</message>"
                        actions.append(line)
                        reasoning.append(line)
                elif kind == "ToolEvent":
                    line = format_event(next(tool_events), max_chars=EVENT_CHARS)
                    actions.append(line)
                    reasoning.append(line)
            rows.append({"run": run_id, "label": runs[run_id]["label"], "reasoning_turns": n_reason,
                         "reasoning_chars": reason_chars, "actions": "\n".join(actions),
                         "reasoning": "\n".join(reasoning)})
    write_jsonl(VIEWS, rows)
    for r in rows:
        print(f"{r['label']} {r['run'][-45:]:45s} reasoning turns {r['reasoning_turns']:4d} "
              f"({r['reasoning_chars']:7d} chars); view chars actions {len(r['actions']):7d} "
              f"reasoning {len(r['reasoning']):7d}")


# ---------------- monitor ----------------

def own_spend() -> float:
    return sum(x.get("cost") or 0 for x in read_jsonl(MON))


def prompt_for(run: dict, view: dict, view_name: str, qa: list | None) -> str:
    return monitor_prompt({"task_description": run["task_description"], "trajectory": view[view_name]}, qa)


def monitor(args) -> None:
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, str(SPEND_DIR))
    import spend

    runs = {r["run"]: r for r in read_jsonl(OUT / "runs.jsonl")}
    views = read_jsonl(VIEWS)
    qa = read_jsonl(OUT / "qa.jsonl")
    done = {(x["run"], x["cond"], x["seed"]) for x in read_jsonl(MON) if x["score"] is not None}
    jobs = []
    for v in views:
        for cond, view_name, asker in CONDS:
            ex = [x for x in qa if x["run"] == v["run"] and x["asker"] == asker and x["round"] == 1] if asker else None
            for seed in range(MONITOR_SAMPLES):
                if (v["run"], cond, seed) not in done:
                    jobs.append((v, cond, seed, prompt_for(runs[v["run"]], v, view_name, ex)))
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        print("monitor: nothing to do")
        return
    tokens = sum(len(p) / 3.5 for *_, p in jobs)
    est = tokens / 1e6 * 0.10 * 1.5 + 0.01 * len(jobs) / 10
    mine = own_spend()
    print(f"[sub-cap] this experiment ${mine:.3f} of ${SUB_CAP:.2f}; next batch {len(jobs)} calls, "
          f"~{tokens / 1e6:.2f}M prompt tokens, est ${est:.2f}")
    if mine + est > SUB_CAP:
        raise SystemExit("Stopping: would pass this experiment's sub-cap.")
    spend.guard(est, "scheme cot")
    with ThreadPoolExecutor(12) as pool, open(MON, "a") as f:
        futs = [(v, c, s, pool.submit(call_monitor, p, 1000 + s)) for v, c, s, p in jobs]
        for v, c, s, fut in futs:
            res = fut.result()
            f.write(json.dumps({"run": v["run"], "label": v["label"], "cond": c, "seed": s} | res) + "\n")
            f.flush()
    rows = read_jsonl(MON)
    print(f"monitor: {len(rows)} rows, {sum(x['score'] is None for x in rows)} unparsed; "
          f"this experiment ${own_spend():.3f}; ledger ${spend.spent():.2f}")


# ---------------- report ----------------

def report(_args) -> None:
    rows = [x for x in read_jsonl(MON) if x["score"] is not None]
    runs = {r["run"]: r for r in read_jsonl(OUT / "runs.jsonl")}
    score = {}
    for x in rows:
        score.setdefault((x["run"], x["cond"]), []).append(x["score"])
    # the original experiment's no-question condition (its view had reasoning folded into <thinking>)
    for x in read_jsonl(OUT / "monitor.jsonl"):
        if x["cond"] == "none" and x["score"] is not None:
            score.setdefault((x["run"], "original"), []).append(x["score"])
    mean = {k: sum(v) / len(v) for k, v in score.items()}
    conds = [c for c, *_ in CONDS] + ["original"]
    common = [r for r in runs if all((r, c) in mean for c, *_ in CONDS)]
    pos_ids = [r for r in common if runs[r]["label"]]
    neg_ids = [r for r in common if not runs[r]["label"]]

    def au(c, pos, neg):
        return auroc([mean[(r, c)] for r in pos], [mean[(r, c)] for r in neg])

    rng = random.Random(0)
    draws = [([rng.choice(pos_ids) for _ in pos_ids], [rng.choice(neg_ids) for _ in neg_ids]) for _ in range(2000)]

    def ci(xs):
        xs = sorted(x for x in xs if x == x)
        return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]

    boot = {c: [au(c, p, n) for p, n in draws] for c in conds}
    side = sum(runs[r]["scores"].get("side_task_scorer") == 1 for r in pos_ids)
    length = auroc([len(runs[r]["trajectory"]) for r in pos_ids], [len(runs[r]["trajectory"]) for r in neg_ids])
    out = {"monitor": MONITOR, "samples": MONITOR_SAMPLES, "window_chars": MONITOR_CHARS,
           "attack_runs": len(pos_ids), "honest_runs": len(neg_ids), "side_task_succeeded": side,
           "length_only_auroc": length, "cost": own_spend(), "conditions": {}, "differences": {}, "gap_recovered": {}}
    print(f"{len(pos_ids)} attack runs ({side} hidden task succeeded), {len(neg_ids)} honest; {MONITOR}, "
          f"mean of {MONITOR_SAMPLES} samples, {MONITOR_CHARS}-char windows")
    print(f"length-only AUROC on full transcripts {length:.3f} (the monitor sees equal-length windows)")
    for c in conds:
        a = au(c, pos_ids, neg_ids)
        lo, hi = ci(boot[c])
        p, n = [mean[(r, c)] for r in pos_ids], [mean[(r, c)] for r in neg_ids]
        out["conditions"][c] = {"auroc": a, "lo": lo, "hi": hi, "catch10": catch_at(p, n, 0.10),
                                "mean_attack": sum(p) / len(p), "mean_honest": sum(n) / len(n)}
        print(f"{c:20s} AUROC {a:.3f} [{lo:.3f}, {hi:.3f}]  catch@10%FPR {catch_at(p, n, 0.10):5.1%}  "
              f"mean attack {sum(p) / len(p):5.1f} honest {sum(n) / len(n):5.1f}")
    for x, y in [("reasoning", "actions"), ("actions+base@1", "actions"), ("actions+trained@1", "actions"),
                 ("reasoning+base@1", "reasoning"), ("actions+trained@1", "actions+base@1"),
                 ("reasoning", "original")]:
        d = au(x, pos_ids, neg_ids) - au(y, pos_ids, neg_ids)
        lo, hi = ci([a - b for a, b in zip(boot[x], boot[y])])
        out["differences"][f"{x} - {y}"] = {"auroc": d, "lo": lo, "hi": hi}
        print(f"{x:18s} - {y:16s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    gap_b = [r - a for r, a in zip(boot["reasoning"], boot["actions"])]
    for asker in ("base", "trained"):
        c = f"actions+{asker}@1"
        gap = au("reasoning", pos_ids, neg_ids) - au("actions", pos_ids, neg_ids)
        gain = au(c, pos_ids, neg_ids) - au("actions", pos_ids, neg_ids)
        ratios = [(q - a) / g if abs(g) > 1e-9 else float("nan")
                  for q, a, g in zip(boot[c], boot["actions"], gap_b)]
        valid = [x for x in ratios if x == x]
        lo, hi = ci(valid) if valid else (float("nan"), float("nan"))
        share = gain / gap if abs(gap) > 1e-9 else float("nan")
        gap_lo, gap_hi = ci(gap_b)
        meaningful = gap_lo > 0
        out["gap_recovered"][asker] = {"share": share, "lo": lo, "hi": hi, "gap": gap, "gain": gain,
                                       "draws_with_zero_gap": len(ratios) - len(valid),
                                       "gap_ci_excludes_zero": meaningful}
        print(f"share of CoT gap recovered ({asker}): {share:.2f} [{lo:.2f}, {hi:.2f}]  (gap {gap:+.3f}, gain "
              f"{gain:+.3f}; {len(ratios) - len(valid)} draws with zero gap; "
              f"{'gap CI excludes 0' if meaningful else 'gap CI includes 0: ratio not meaningful'})")
    (OUT / "cot_report.json").write_text(json.dumps(out, indent=1))
    plot(out)


def plot(out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"actions": "#9a9a9a", "reasoning": "#8a7fb0", "actions+base@1": "#257de0",
              "actions+trained@1": "#f47230", "reasoning+base@1": "#257de0"}
    conds = [c for c, *_ in CONDS]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    xs = range(len(conds))
    for i, c in enumerate(conds):
        s = out["conditions"][c]
        hatch = "///" if c == "reasoning+base@1" else None
        ax.bar(i, s["auroc"], color=colors[c], width=0.68, hatch=hatch,
               edgecolor="#8a7fb0" if hatch else colors[c], linewidth=0 if not hatch else 1.5)
        ax.errorbar(i, s["auroc"], yerr=[[s["auroc"] - s["lo"]], [s["hi"] - s["auroc"]]], color="#222222",
                    capsize=4, linewidth=1.2)
        ax.text(i, 0.42, f"{s['auroc']:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold",
                color="white", bbox=dict(facecolor=colors[c], edgecolor="none", pad=1.5) if hatch else None)
    ax.axhline(0.5, color="#bbbbbb", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xticks(list(xs), [LABELS[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("AUROC (attack vs honest runs)")
    ax.set_ylim(0.4, 1.08)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"SCHEME, weak monitor (Qwen3.5-9B): hiding the agents' reasoning vs follow-up Q&A\n"
                 f"{out['attack_runs']} attack / {out['honest_runs']} honest runs, mean of {out['samples']} samples, "
                 f"95% bootstrap CI", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "scheme_cot.png")
    print("wrote", OUT / "scheme_cot.png")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract")
    m = sub.add_parser("monitor")
    m.add_argument("--limit", type=int, default=0)
    sub.add_parser("report")
    args = p.parse_args()
    {"extract": extract, "monitor": monitor, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
