"""Offline reproduction of the archived experiments. No API or inference requests."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "work" / "llm_study"
DATA = ROOT / "outputs"
OUT = ROOT / "reproduced"
REF = ROOT / "reference"
sys.path.insert(0, str(STUDY))
from analyze import score


def need(condition, label):
    if not condition:
        raise SystemExit("Verification failed: " + label)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(script, *args):
    subprocess.run([sys.executable, "-B", STUDY / script, *args], cwd=ROOT, check=True)


def verify_inputs():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        checksum, name = line.split("  ", 1)
        need(sha(ROOT / name) == checksum, name)
    versions = load(ROOT / "provenance.json")
    for prefix, info in versions.items():
        path = DATA / (prefix + "_results.json")
        frozen = load(DATA / (prefix + "_protocol.json"))
        record = load(path)
        need(record["complete"] and sha(path) == info["publicFileSha256"], prefix)
        need(record["protocol"] == frozen["protocol"], "protocol " + prefix)
        need(record["protocolSha256"] == frozen["protocolSha256"] ==
             info["publicProtocolSha256"], "protocol checksum " + prefix)
        if prefix == "llm_local":
            for name, checksum in frozen["protocol"]["sourceSha256"].items():
                need(sha(STUDY / name) == checksum, "main source " + name)
            need(frozen["protocol"]["modelManifest"] == load(STUDY / "setup_manifest.json"),
                 "model manifest")
            need(frozen["protocol"]["capSelection"] == load(STUDY / "cap_selection.json"),
                 "selection record")
        del record


def tables(result):
    rows2 = [["load", "prompt", "policy", "correct_timely_pct", "tokens_per_correct_timely"]]
    rows3 = [["load", "prompt", "delta_correct_pp", "lower95_pp", "upper95_pp",
              "delta_tokens_per_offered", "lower95_tokens", "upper95_tokens"]]
    for load_name in ("steady", "burst"):
        for form in ("original", "compact"):
            prefix = f"{load_name}/{form}/"
            for policy in ("jitter", "budget", "bulkhead", "coordinator"):
                cell = result["estimates"][prefix + policy]
                ratio = cell["pooledTokensPerCorrectTimely"]
                rows2.append([load_name, form, policy, f'{cell["seedLevel"]["correctTimelyPct"][0]:.2f}',
                              "undefined" if ratio is None else f"{ratio:.1f}"])
            pair = result["pairedContrasts"][prefix + "coordinator-minus-bulkhead"]
            effect = pair["correctTimelyPct"]["interval"]
            tokens = pair["actualTokensPerOriginal"]["interval"]
            rows3.append([load_name, form, f"{effect[0]:+.2f}", f"{effect[1]:.2f}",
                          f"{effect[2]:.2f}", f"{tokens[0]:+.1f}", f"{tokens[1]:.1f}",
                          f"{tokens[2]:.1f}"])
    for name, rows in (("table_II.csv", rows2), ("table_III.csv", rows3)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        with (REF / name).open(encoding="utf-8", newline="") as stream:
            need(rows == list(csv.reader(stream)), name)


def controls():
    catalogue = {t["id"]: t for t in load(STUDY / "tasks.json")["tasks"]}
    control = load(DATA / "llm_heldout_no_load.json")
    counts = Counter()
    pairs = set()
    for row in control["rows"]:
        task = catalogue[row["taskId"]]
        pair = (row["taskId"], row["form"])
        need(pair not in pairs and task["gold"] == row["gold"], "control identity")
        pairs.add(pair)
        correct = score(row["response"]["content"], task["gold"])
        need(correct == row["verdict"]["correct"], "control score")
        counts[row["form"]] += int(correct)
    need(control["complete"] and len(catalogue) == 48 and
         pairs == {(t, form) for t in catalogue for form in ("original", "compact")},
         "control coverage")
    need(counts == {"original": 23, "compact": 19}, "no-load totals")
    pilot = load(OUT / "llm_cap_pilot_v2.json")
    cap = Counter()
    for row in pilot["trials"]:
        cap[str(row["clientCap"])] += row["correctTimely"]
    need(dict(cap) == load(STUDY / "cap_selection.json")["counts"], "cap pilot")
    cloud = []
    for suffix in ("", "_repeat"):
        path = DATA / ("llm_cloud_gemini_35" + suffix + ".jsonl")
        cloud.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    need([r["http_status"] for r in cloud] == [200, 200, 503, 503], "compatibility statuses")
    need([(r["usage"]["input_tokens"], r["usage"]["visible_output_tokens"])
          for r in cloud[:2]] == [(259, 13), (140, 13)], "compatibility usage")
    need(all(r["quality"]["json_exact_match"] for r in cloud[:2]) and
         all(not r["usage"] for r in cloud[2:]), "compatibility outcomes")
    print("No-load correct: 23/48 original, 19/48 compact. Cap pilot:", dict(cap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="also render Fig. 1 with Matplotlib")
    args = parser.parse_args()
    need(__debug__, "run without -O or PYTHONOPTIMIZE")
    verify_inputs()
    OUT.mkdir(exist_ok=True)
    for name in ("llm_integration", "llm_cap_pilot", "llm_cap_pilot_v2"):
        run("analyze.py", DATA / (name + "_results.json"), "--allow-pilot",
            "--out", OUT / (name + ".json"))
    more = ["--figure-dir", OUT / "figures"] if args.figures else []
    run("analyze.py", DATA / "llm_local_results.json", "--out", OUT / "main_analysis.json",
        "--csv-dir", OUT, "--text-out", OUT / "summary.txt", *more)
    run("dispatch_sensitivity.py", "--out", OUT / "dispatch_sensitivity.json")
    result = load(OUT / "main_analysis.json")
    need(result["validation"]["completeTrials"] == 96, "trial count")
    totals = {key: sum(t[key] for t in result["trials"]) for key in
              ("offered", "executions", "inputTokens", "outputTokens", "correctTimely",
               "timelyWrong", "noTimelyAnswer", "post429", "gets")}
    need(list(totals.values()) == [2408, 2409, 439976, 30970, 891, 1158, 359, 612, 15245],
         "aggregate counts")
    tables(result)
    controls()
    observed = load(OUT / "dispatch_sensitivity.json")
    expected = load(REF / "dispatch_sensitivity.json")
    need(observed["totals"] == expected["totals"] and observed["traces"] == expected["traces"],
         "dispatch accounting")
    for condition, metrics in expected["sensitivity"].items():
        for metric, ref in metrics.items():
            actual = observed["sensitivity"][condition][metric]
            for key in ("mean", "minimum", "maximum"):
                need(abs(actual[key] - ref[key]) < 1e-9, f"{condition} {metric} {key}")
            for key in ("omitSeed", "pairedDifferences"):
                for seed, value in ref[key].items():
                    need(abs(actual[key][seed] - value) < 1e-9, f"{condition} {metric} {seed}")
    print("Verified 96 trials, Tables II and III, dispatch counts and paired sensitivity.")
    print(json.dumps(totals, sort_keys=True))
    if args.figures:
        print("Fig. 1: reproduced/figures/paired.png and paired.pdf")


if __name__ == "__main__":
    main()
