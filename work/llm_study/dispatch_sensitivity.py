"""Post hoc accounting and paired leave-one-seed-out checks on the frozen HTTP runs."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import argparse
import json

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/llm_local_results.json"
OUTPUT = Path(__file__).with_name("dispatch_sensitivity.json")


def trace(trial):
    client = trial["client"]
    arrivals = trial["arrivals"]
    jobs = trial["service"]["jobs"]
    outcomes = {o["opId"]: o for o in client["outcomes"]}
    assert set(outcomes) == set(range(len(arrivals)))
    dispatched = {p["opId"] for p in client["posts"]}
    assert dispatched == {o["opId"] for o in outcomes.values() if o["initialSent"]}
    denied = [p["opId"] for p in client["posts"] if p["status"] == 429]
    c = Counter(offered=len(outcomes), neverSent=len(outcomes)-len(dispatched),
                posts=len(client["posts"]), post429=len(denied), tasksWith429=len(set(denied)),
                correct=0, timelyWrong=0, sentWithoutTimelyAnswer=0,
                generations=len(jobs), lateGenerations=0, lateJobTokens=0, tokens=0)
    for op, o in outcomes.items():
        assert o["taskId"] == arrivals[op]["taskId"]
        assert abs(o["deadlineMs"]-arrivals[op]["at"]-trial["config"]["deadlineMs"]) < .01
        timely = o["answerObservedMs"] is not None and o["answerObservedMs"] <= o["deadlineMs"]
        assert timely == o["timely"]
        if op not in dispatched:
            assert not timely and o["exitReason"] == "admission-ended"
        elif not timely:
            c["sentWithoutTimelyAnswer"] += 1
        elif o["correctTimely"]:
            c["correct"] += 1
        else:
            c["timelyWrong"] += 1
    c["noTimelyAnswer"] = c["neverSent"] + c["sentWithoutTimelyAnswer"]
    assert c["offered"] == c["noTimelyAnswer"] + c["timelyWrong"] + c["correct"]
    for j in jobs:
        assert j["opId"] in dispatched
        native = j["rawResponse"]
        tokens = native["tokens_evaluated"] + native["tokens_predicted"]
        assert tokens == j["usage"]["total_tokens"]
        c["tokens"] += tokens
        if j["nativeFinishMs"] > outcomes[j["opId"]]["deadlineMs"]:
            c["lateGenerations"] += 1
            c["lateJobTokens"] += tokens
    return dict(c)


def omissions(values):
    reduced = {s: mean(x for other,x in values.items() if s != other) for s in values}
    return dict(pairedDifferences=values, mean=mean(values.values()), omitSeed=reduced,
                minimum=min(reduced.values()), maximum=max(reduced.values()))


def compute(source=INPUT):
    raw = source.read_bytes()
    data = json.loads(raw)
    assert data["complete"] and len(data["trials"]) == 96
    runs = defaultdict(dict)
    arrivals = {}
    for t in data["trials"]:
        seed = str(t["seed"])
        key = "/".join((t["profile"], t["form"], t["policy"]))
        assert seed not in runs[key]
        assert arrivals.setdefault((t["profile"],seed), t["arrivals"]) == t["arrivals"]
        runs[key][seed] = trace(t)
    seeds = sorted(next(iter(runs.values())))
    assert len(seeds) == 6 and len(runs) == 16 and all(sorted(g) == seeds for g in runs.values())
    totals, effects = {}, {}
    for k,g in runs.items():
        totals[k] = {field: sum(v[field] for v in g.values()) for field in g[seeds[0]]}
    for load in ("steady","burst"):
        for metric,field,scale in (("correctTimelyPP","correct",100),("tokensPerOffered","tokens",1)):
            forms = {}
            for form in ("original","compact"):
                prefix = load + "/" + form
                b = runs[prefix+"/bulkhead"]
                c = runs[prefix+"/coordinator"]
                diffs = {s: scale * (c[s][field]-b[s][field])/b[s]["offered"] for s in seeds}
                effects.setdefault(prefix,{})[metric] = omissions(diffs)
                forms[form] = diffs
            interaction = {s: forms["compact"][s]-forms["original"][s] for s in seeds}
            effects.setdefault(load+"/interaction",{})[metric] = omissions(interaction)
    return dict(rawSha256=sha256(raw).hexdigest(),
                scope="Post hoc. Equal weights by seed. Coordinator minus Bulkhead. "
                      "Interaction is compact minus original. Ranges are not confidence intervals.",
                accounting="neverSent counts tasks without a POST. post429 counts attempts. "
                           "lateJobTokens includes the full usage of each generation whose "
                           "native finish time exceeded its original task deadline.",
                totals=totals, sensitivity=effects, traces=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = compute()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(args.out, result["rawSha256"])
