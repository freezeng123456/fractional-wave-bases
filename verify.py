"""Check saved numerical evidence. This does not reconstruct the underlying fields."""
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row]


def check(condition, label):
    if not condition:
        raise ValueError(label)


for manifest in ROOT.rglob("*.sha256"):
    for row in manifest.read_text().splitlines():
        digest, name = row.split(None, 1)
        path = manifest.parent / name.strip()
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, path)
print("Frozen source hashes match")

def check_prefixes(rows, count, label):
    check(sum(len(r['high']) for r in rows) == count, label)
    for r in rows:
        check(r.get("passed", r.get("ok")), r["sha"])
        check(0 <= max(r["high"]) <= r["bound"] <= 1e-6, r["sha"])
    print(label, count, "distinct prefixes, largest upper endpoint", max(max(x["high"]) for x in rows))


witness = OUT / "WaveOrder/results/leading.jsonl"
digest = (ROOT / "work/cycle83/polecritic/replay.log").read_text().splitlines()[0].split()[-1]
check(hashlib.sha256(witness.read_bytes()).hexdigest() == digest, "witness hash")
print("Leading-constant witnesses match the interval review")
pairs = OUT / "WavePairs/results"
check_prefixes(lines(pairs / "audit0.jsonl") + lines(pairs / "audit1.jsonl"), 32768, "C84")

for design in [False, True]:
    costs = {}
    for mode in ("pair", "poly", "real"):
        runs = [read(f) for f in (pairs / "held").glob(f"1_{mode}_*.json")]
        check(len(runs) == 3, mode)
        setup = median(r["setup_cpu"] + (r["proposal_s"] * 1e9 if design else 0) for r in runs)
        query = median(mean(x["cpu"] for x in r["rows"]) for r in runs)
        costs[mode] = lambda k, a=setup, b=query: a + k*b
    for control in ("poly", "real"):
        q = next(k for k in range(1, 10000) if costs["pair"](k) < costs[control](k))
        print("C84 grid B, first win vs", control, "including design" if design else "prepared", q)

reset = OUT / "WaveReset/results"
check_prefixes(lines(reset / "audit.jsonl"), 17280, "C87")
for mode in ("plain", "six", "auto"):
    records = [read(p) for p in (reset / "held").glob(mode + "_*.json")]
    grids = [g for r in records for g in r["grids"] if g["grid"] == 2]
    check(len(grids) == 3, mode)
    query = median(mean(x["cpu"] for x in g["rows"]) for g in grids)
    print("C87 alternating schedule", mode, "median query CPU ms", round(query / 1e6, 4))

lift = OUT / "WaveLift/results"
audits = {}
for i in range(4):
    replay = read(lift / f"replay{i}.json")
    rows = lines(lift / f"audit{i}.jsonl")
    check(replay["ok"] and len(rows) == replay["keys"], i)
    for row in rows:
        audits[i, row["j"], row["sha"]] = row
check_prefixes(list(audits.values()), 19200, "C89")
times, matches = {}, 0
for file in sorted((lift / "held").glob("*.json")):
    launch = read(file)
    for case in launch["cases"]:
        for row in case["rows"]:
            q = audits[case["s"], row["j"], row["sha"]]
            check(max(q["high"]) <= row["bound"] <= 1e-6, file)
            matches += len(q["high"])
        if case["s"] == 0:
            elapsed = case["setup"] + case["rows"][0]["wall"] + case["release"]
            times.setdefault(launch["arm"], []).append(elapsed / 1e6)
check(matches == 283392, matches)
for arm in sorted(times, key=lambda a: median(times[a])):
    check(len(times[arm]) == 3, arm)
    print("C89 primary", arm, "median first-history wall ms", round(median(times[arm]), 3))
