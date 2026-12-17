"""Summarize observed results, including unfinished batches without imputation."""
from pathlib import Path
from run import read, save
from five_users import ROOT, USERS, OUT

def main():
    data = read(ROOT.parents[1] / "mega_stratified150" / "dataset.json")
    expanded = OUT/"final-targets-100.json"
    targets = read(expanded) if expanded.exists() else data["targets"]
    groups = {n: [] for n in range(1, 5)}
    users = {}
    for u in USERS:
        folder = OUT / u
        batch_size = len(data["histories"][u]) // 4
        rows = []
        for n in groups:
            p = folder / f"predictions-{n:02}.json"
            predictions = read(p) if n < 4 and p.exists() else []
            hits = sum(q["score"] for q in predictions)
            baseline = sum(q["empty_score"] for q in predictions)
            stat = dict(batch=n, expected=batch_size if n < 4 else 0, history_count=batch_size,
                        simulated=n<4, answered=len(predictions),
                        hits=hits, baseline_hits=baseline,
                        accuracy=hits/len(predictions) if predictions else None,
                        baseline_accuracy=baseline/len(predictions) if predictions else None,
                        updated=(folder/f"batch-{n:02}.json").exists())
            rows.append(stat)
            groups[n].append(stat)
        final = folder / "summary.json"
        partial = folder / "final-predictions.json"
        expected = {t["id"] for t in targets if t["user"]==u}
        results = read(partial) if partial.exists() else (read(final)["targets"] if final.exists() else [])
        users[u] = dict(batches=rows, targets=[t for t in results if t["id"] in expected],
                        expected_targets=len(expected))
    overall = []
    for n, rows in groups.items():
        answered = sum(r["answered"] for r in rows)
        hits = sum(r["hits"] for r in rows)
        base = sum(r["baseline_hits"] for r in rows)
        overall.append(dict(batch=n, expected=sum(r["expected"] for r in rows),
                            history_count=sum(r["history_count"] for r in rows),
                            updated_users=sum(r["updated"] for r in rows), simulated=n<4,
                            answered=answered, hits=hits, baseline_hits=base,
                            accuracy=hits/answered if answered else None,
                            baseline_accuracy=base/answered if answered else None))
    final_rows = [t for u in users.values() for t in u["targets"]]
    report = dict(users=users, overall=overall, final=dict(
        expected=len(targets), answered=len(final_rows), hits=sum(t["score"] for t in final_rows)))
    save(OUT / "progress.json", report)
    if all(len(users[u]["targets"]) == users[u]["expected_targets"] and all(
            b["updated"] for b in users[u]["batches"]) for u in USERS):
        profiles = {}
        for u in USERS:
            versions = []
            for n in groups:
                checkpoint = read(OUT / u / f"batch-{n:02}.json")
                versions.append(dict(batch=n, profile=checkpoint["state"]["profile"],
                                     weights=checkpoint["stats"]["weights"]))
            profiles[u] = dict(versions=versions, targets=users[u]["targets"])
        save(OUT / "final_profiles.json", profiles)
    print(overall)

if __name__ == "__main__":
    main()
