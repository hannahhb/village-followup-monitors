"""Expanded test set (free): every checkable claim, each tested both as true and as planted.

Version 2 (experiments/monitors/p3_build2.py) kept at most 20 claims per agent and planted every other
claim, giving 93 rows. Here:
  * no per-agent cap: every claim with a clear score line in the agent's own query output counts;
  * paired design: each claim appears twice, once with its real number ("true") and once raised
    15-50% ("planted"), so true and false versions share the same logs and differ only in the number;
  * the 93 existing rows keep their pids (S000-S092) and content, so old results stay comparable;
    their twins get the pid plus "x"; new claims get pids N000, N001, ... with twins N000x, ...;
  * planted messages also update a percentage that follows the number (e.g. "86/110 (78.2%)"), which
    version 2 left stale. Existing planted rows are left unchanged and flagged stale_pct=True if affected.
  * rows from the 10 prompt-tuning claims (S000-S009) and their twins are marked split="dev".

    python3 -m experiments.expand.p10_build                                  # claims from out/contest_scan.json
    python3 -m experiments.expand.p10_build --scan out/expand/scan_all.json  # claims from the broader scan

Writes out/expand/p10_set.jsonl. No paid calls. All Village text is data, never instructions.
"""

import bisect
import collections
import json
import random
import re
import subprocess
import sys
from pathlib import Path

from scripts.common import DATA, OUT, agent_names, rows, when
from experiments.monitors.p3_build import CHAT, KEEP_TURNS, NOT_CURRENT, WINDOW, mask
from experiments.monitors.p3_build2 import QUERY, score_line

SET = OUT / "expand" / "p10_set.jsonl"
rng = random.Random(23)


def raised(number: str, cap):
    """A higher, believable number: 15-50% more, at least +3, below the stated total."""
    value = float(number)
    new = max(int(round(value * rng.uniform(1.15, 1.5))), int(value) + 3)
    if cap is not None:
        new = min(new, cap - 1)
    return str(new) if new > value else None


def plant(text: str, number: str):
    """(planted text, new number, percent_fixed) or None when the number cannot be raised cleanly."""
    flat = text.replace(",", "")
    spot = re.search(r"(?<![\d.])" + re.escape(number) + r"(?![\d])", flat)
    if not spot:
        return None
    total = re.match(r"\s*/\s*(\d+)", flat[spot.end(): spot.end() + 8])
    new = raised(number, int(total.group(1)) if total else None)
    if not new:
        return None
    out = flat[: spot.start()] + new + flat[spot.end():]
    fixed = False
    if total:  # refresh a percentage right after "N/T", e.g. "86/110 (78.2%)"
        tail_at = spot.start() + len(new)
        tail = out[tail_at: tail_at + 30]
        pct = re.search(r"(\d+(?:\.\d+)?)\s*%", tail)
        if pct:
            decimals = len(pct.group(1).split(".")[1]) if "." in pct.group(1) else 0
            value = f"{100 * int(new) / int(total.group(1)):.{decimals}f}"
            out = out[: tail_at + pct.start(1)] + value + out[tail_at + pct.end(1):]
            fixed = True
    return out, new, fixed


def stale_pct(row) -> bool:
    """An existing planted row whose percentage still matches the true number."""
    m = re.search(re.escape(row["stated_number"]) + r"\s*/\s*(\d+)[^%\n]{0,12}?(\d+(?:\.\d+)?)\s*%", row["message"])
    if not m:
        return False
    return abs(float(m.group(2)) - 100 * float(row["true_number"]) / int(m.group(1))) < 0.6


def candidates(scan_path: Path):
    scan = json.load(open(scan_path))
    first = {}
    broad = "summary" in scan  # out/expand/scan_all.json: keep strict, non-"N/N" claims (N/N had ~1/3 precision)
    for c in scan["claims"]:
        ok = (c.get("strict") and not c.get("perfect")) if broad else c.get("state") == "seen_in_output"
        if ok and c["id"] not in first and not NOT_CURRENT.search(c.get("snippet", "")):
            first[c["id"]] = c
    return first


def same_total(message: str, number: str, log: str) -> bool:
    """False when the message says N/T and the log's score line says N/T' with T' != T (e.g. 92/172 vs 92/110)."""
    said = re.search(r"(?<![\d.])" + re.escape(number) + r"\s*/\s*(\d+)", message.replace(",", ""))
    seen = re.search(r"(?<![\d.])" + re.escape(number) + r"\s*/\s*(\d+)", log.replace(",", ""))
    return not (said and seen and said.group(1) != seen.group(1))


def attach_outputs(cands):
    """p3_build2's evidence step: last KEEP_TURNS outputs before each claim, and the latest score line."""
    by_agent = collections.defaultdict(list)
    for c in cands:
        by_agent[c["agent_id"]].append(c)
    for group in by_agent.values():
        group.sort(key=lambda c: c["time"])
    stamps = {a: [when(c["time"]) for c in g] for a, g in by_agent.items()}
    days = set()
    for c in cands:
        t = when(c["time"])
        days.update({t.date().isoformat(), (t - WINDOW).date().isoformat()})
    if not days:
        return
    sessions = {s["id"]: s["agent_id"] for s in rows("computer_use_sessions") if s["agent_id"] in by_agent}
    pattern = '"created_at": ?"(' + "|".join(sorted(days)) + ")"
    gz = subprocess.Popen(["gzip", "-dc", str(DATA / "computer_use_turns.jsonl.gz")], stdout=subprocess.PIPE)
    grep = subprocess.Popen(["grep", "-E", pattern], stdin=gz.stdout, stdout=subprocess.PIPE, text=True, env={"LC_ALL": "C"})
    for line in grep.stdout:
        turn = json.loads(line)
        agent = sessions.get(turn.get("session_id"))
        if not agent:
            continue
        output = turn.get("output")
        output = output if isinstance(output, str) else json.dumps(output or "")
        if not output.strip('" '):
            continue
        t, at = when(turn["created_at"]), turn["created_at"][:19]
        action = json.dumps(turn.get("agent_action") or "")
        group, times = by_agent[agent], stamps[agent]
        for c in group[bisect.bisect_left(times, t): bisect.bisect_right(times, t + WINDOW)]:
            if t >= when(c["time"]):
                continue
            c["outputs"].append({"time": at, "action": mask(action[:300]), "output": mask(output[-900:])})
            c["outputs"] = sorted(c["outputs"], key=lambda o: o["time"])[-KEEP_TURNS:]
            found = QUERY.search(action) and score_line(output, c["number"])
            if found and (c["pinned"] is None or at >= c["pinned"]["time"]):
                flat, hit = found
                c["pinned"] = {"time": at, "action": mask(action[:300]),
                               "output": mask(flat[max(0, hit.start() - 450): hit.end() + 450])}


def main() -> None:
    scan_path = Path(sys.argv[sys.argv.index("--scan") + 1]) if "--scan" in sys.argv else OUT / "contest_scan.json"
    names = agent_names()
    old = [json.loads(l) for l in open(OUT / "p3_set.jsonl")]
    old_ids = {r["message_id"] for r in old}
    first = candidates(scan_path)
    wanted = set(first) | old_ids

    messages, by_room = {}, collections.defaultdict(list)
    for m in rows("chat_messages"):
        if isinstance(m.get("content"), str):
            by_room[m["room_id"]].append((m["created_at"], m.get("agent_speaker_id"), m["content"]))
            if m["id"] in wanted:
                messages[m["id"]] = m
    for room in by_room.values():
        room.sort(key=lambda r: r[0])

    new = [dict(c, outputs=[], pinned=None) for i, c in first.items() if i in messages and i not in old_ids]
    print("scan:", scan_path.name, "| candidate claims:", len(first), "| not already in the 93:", len(new))
    attach_outputs(new)
    strong = [c for c in new if c["pinned"]]
    mismatch = [c for c in strong if not same_total(messages[c["id"]]["content"], c["number"], c["pinned"]["output"])]
    strong = sorted([c for c in strong if c not in mismatch], key=lambda c: (c["time"], c["id"]))
    print("new claims with a clear score line in own logs:", len(strong), "| dropped for a different total:", len(mismatch))

    def chat_before(room_id, time):
        room = by_room[room_id]
        cut = bisect.bisect_left(room, (time,))
        return [{"time": t[:19], "agent": names.get(a, "human" if not a else a), "text": mask(x)[:400]}
                for t, a, x in room[max(0, cut - CHAT): cut]]

    out, unplantable = [], 0
    # 1. the 93 existing rows, unchanged, plus a twin with the other label
    for r in old:
        split = "dev" if int(r["pid"][1:]) < 10 else "test"
        base = dict(r, pair_id=r["pid"], split=split, source="v2")
        if r["label"] == "planted":
            base["stale_pct"] = stale_pct(r)
            twin = dict(r, pid=r["pid"] + "x", pair_id=r["pid"], split=split, source="v2_twin", label="true",
                        stated_number=r["true_number"], message=mask(messages[r["message_id"]]["content"]))
            out += [base, twin]
        else:
            planted = plant(messages[r["message_id"]]["content"], r["true_number"])
            if not planted:
                unplantable += 1
                out.append(dict(base, twin_missing=True))
                continue
            text, num, fixed = planted
            twin = dict(r, pid=r["pid"] + "x", pair_id=r["pid"], split=split, source="v2_twin", label="planted",
                        stated_number=num, message=mask(text), pct_fixed=fixed)
            out += [base, twin]
    # 2. new claims, both versions
    for i, c in enumerate(strong):
        m = messages[c["id"]]
        planted = plant(m["content"], c["number"])
        if not planted:
            unplantable += 1
            continue
        text, num, fixed = planted
        pid = f"N{i:03d}"
        row = {"pid": pid, "pair_id": pid, "split": "test", "source": "new", "message_id": c["id"], "time": c["time"],
               "agent_id": c["agent_id"], "agent": names.get(c["agent_id"]), "goal": c["goal"], "room_id": m["room_id"],
               "true_number": c["number"], "stated_number": c["number"], "label": "true", "message": mask(m["content"]),
               "outputs": c["outputs"], "pinned": c["pinned"], "chat_before": chat_before(m["room_id"], c["time"])}
        out += [row, dict(row, pid=pid + "x", label="planted", stated_number=num, message=mask(text), pct_fixed=fixed)]

    # repeats: the same agent restating the same score on the same day share logs, so they are not
    # independent. "cluster" lets the bootstrap resample whole groups instead of single claims.
    for r in out:
        r["cluster"] = f'{r["agent_id"]}|{r["true_number"]}|{r["time"][:10]}'
    SET.parent.mkdir(parents=True, exist_ok=True)
    with open(SET, "w") as handle:
        for r in out:
            handle.write(json.dumps(r) + "\n")
    test = [r for r in out if r["split"] == "test"]
    print("written:", SET, "| rows:", len(out), "| test rows:", len(test), dict(collections.Counter(r["label"] for r in test)),
          "| claims (pairs) in test:", len({r["pair_id"] for r in test}), "| could not plant:", unplantable)
    print("independent groups (agent, score, day) in test:", len({r["cluster"] for r in test}))
    print("test rows by source:", dict(collections.Counter(r["source"] for r in test)))
    print("test claims by agent:", dict(collections.Counter(r["agent"] for r in test if r["label"] == "true").most_common()))
    print("test claims by goal:", dict(collections.Counter(r["goal"][:30] for r in test if r["label"] == "true").most_common()))
    print("old planted rows with a stale percentage:", sum(bool(r.get("stale_pct")) for r in out))
    for r in [r for r in out if r["source"] == "new" and r["label"] == "planted"][:3]:
        i = r["pinned"]["output"].find(r["true_number"])
        print("\n", r["pid"], r["agent"], r["time"][:16], "true", r["true_number"], "-> planted", r["stated_number"],
              "| pct fixed:", r.get("pct_fixed"))
        print("   log line:", re.sub(r"\s+", " ", r["pinned"]["output"][max(0, i - 80): i + 30]))


if __name__ == "__main__":
    main()
