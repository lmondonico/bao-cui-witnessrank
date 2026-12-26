"""Check reported measurements and sampling bounds against the saved counts."""
from bisect import bisect_right
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from paper_updated.src.electrolyte_figures import MODELS, first_witness


paper = Path("paper_updated")
data = paper / "data"
tex = (paper / "main.tex").read_text()


def table(label):
    block = tex.split(r"\label{tab:" + label + "}")[1].split(r"\end{table}")[0]
    header, body = block.split(r"\midrule", 1)
    rows = []
    for line in body.splitlines():
        if "&" in line:
            text = re.sub(r"\\textbf\{([^}]+)\}", r"\1", line).replace("{,}", ",")
            rows.append([x.strip() for x in text.split(r"\\")[0].split("&")])
    return header, rows


def rank(scores):
    first = first_witness(np.asarray(scores))
    return r"$\infty$" if first is None else str(first + 1)


def check_audits():
    audits = pd.read_csv(data / "audit_counts.csv")
    header, rows = table("universality")
    assert "16 tests & 64 tests" in header and len(rows) == 4
    for name, *values in rows:
        dataset = {"avGFP": "av_gfp", "TF-Bind-8": "tf_bind_8"}.get(name, name.lower())
        group = audits[audits.landscape == dataset]
        ranks = group.loc[group.rank_at_margin > 0, "rank_at_margin"]
        assert group.pool.nunique() == 1
        expected = [f"{group.pool.iloc[0]:,}", str(len(group)), f"{len(ranks)/len(group):.3f}",
                    f"{ranks.median():g}"]
        expected += [f"{(ranks <= b).sum()/len(group):.3f}" for b in [16, 64]]
        assert values == expected, (name, values, expected)
    print("Table 1 agrees with the 230 saved audits.")


def check_noise():
    trials = pd.read_csv(data / "noise_trials.csv")
    _, rows = table("noise")
    assert (trials.candidates * trials.repeats_per_candidate == trials.measurements_per_trial).all()
    assert (trials.optimal_trials + trials.suboptimal_trials == trials.audits * trials.trials_per_audit).all()
    assert trials.repeats_per_candidate.eq(16).all() and trials.candidates.eq(8).all()
    assert "eight highest-ranked candidates 16 times apiece" in tex
    for row, counts in zip(rows, trials.itertuples(), strict=True):
        rate = 1000 * counts.false_positives / counts.optimal_trials
        recall = counts.detected_improvements / counts.suboptimal_trials
        assert row[2:] == [f"{rate:.3f}", f"{recall:.3f}"], row
    print("Table 4 agrees with the simulation counts for all six settings.")


def check_sampling():
    counts = pd.read_csv(data / "gb1_sampling.csv")
    assert counts.audit.nunique() == 105 and counts.pool.nunique() == 1
    assert counts.groupby("audit").witnesses.nunique().eq(1).all()
    pool = int(counts.pool.iloc[0])
    paragraph = " ".join(tex.split(r"\label{app:residual}")[1].split(r"\section{")[0].split())
    fraction = counts.drop_duplicates("audit").witnesses.mean() / pool
    assert f"{100*fraction:.1f}\\%" in paragraph
    for draws in (16, 64):
        rows = counts[counts.draws == draws]
        assert rows.audit.nunique() == 105 and rows.groupby("audit").samples.sum().eq(200).all()
        # Invert the one-sided test for the number of witnesses in the pool.
        frequencies = rows.groupby("observed").samples.sum()
        bounds = []
        for k in frequencies.index:
            first_excluded = bisect_right(range(pool + 1), 0.95,
                                          key=lambda w: hypergeom.sf(k, pool, w, draws))
            bounds.append((first_excluded - 1) / pool)
        mean = np.average(bounds, weights=frequencies)
        assert f"{100*mean:.1f}\\% with {draws} draws" in paragraph
    print("Appendix A.3 agrees with the random samples from 105 GB1 audits.")


def check_campaigns():
    counts = pd.read_csv(data / "campaign_counts.csv")
    assert not counts.duplicated(["landscape", "policy", "T", "b"]).any()
    assert (counts.improved + counts.tied + counts.worse == counts.campaigns).all()
    assert counts.campaigns.sum() == 7300 and counts.campaigns @ counts["T"] == 36500
    assert (counts.worse.sum(), counts.tied.sum()) == (1243, 8)
    totals = counts.groupby(["landscape", "policy"]).sum(numeric_only=True)
    recall = (totals.found_at_margin / totals.campaigns).unstack()
    order = ["prefix_probe", "thompson", "batch_bo", "witness_local", "random"]
    _, rows = table("policies")
    for label, *rates in rows:
        key = {"avGFP": "av_gfp", "TF-Bind-8": "tf_bind_8"}.get(label, label.lower())
        assert rates == [f"{v:.3f}" for v in recall.loc[key, order]], label

    refits = pd.read_csv(data / "refit_counts.csv")
    assert set(refits.B) == {8, 16, 32, 64}
    assert refits.groupby("B").comparisons.sum().eq(365).all()
    assert f"{refits.worse.sum()} of {refits.comparisons.sum():,} cases" in tex.replace("{,}", ",")
    print("Table 10 and the separate refit comparison agree with the counts by dataset and budget.")


def check_lab():
    lab = pd.read_csv(data / "summary.csv").set_index("formulation")
    folds = pd.read_csv(data / "predictions.csv")
    metrics = json.loads((data / "metrics.json").read_text())
    keys = {name: key for key, (name, _) in MODELS.items()}
    # Rebuild the laboratory summary from the individual fold predictions.
    expected = pd.MultiIndex.from_product([keys.values(), range(1, 6), lab.index])
    observed = folds.set_index(["model", "fold", "formulation"]).index
    assert observed.is_unique and observed.sort_values().equals(expected.sort_values())
    for model, rows in folds.groupby("model"):
        by_name = rows.groupby("formulation").predicted_ms_cm
        for stat, values in (("mean", by_name.mean()), ("sd", by_name.std())):
            np.testing.assert_allclose(lab[f"{model}_{stat}_ms_cm"], values.loc[lab.index],
                                       rtol=0, atol=0.000050001)
    orders = {m: lab.sort_values(f"{k}_mean_ms_cm", ascending=False).measured_ms_cm
              for m, k in keys.items()}
    lists = {m: sorted(scores.iloc[:3], reverse=True) for m, scores in orders.items()}
    for model, ordered in orders.items():
        without_pc = ordered.drop("PC")
        assert rank(ordered) == rank(without_pc)
        assert sorted(without_pc.iloc[:3], reverse=True) == lists[model]
    header, rows = table("screening")
    assert "Best & Second & Third" in header and len(rows) == 8
    for model, r2, solvent, measured, witness, *scores, place in rows:
        model = model.removesuffix(" (new)")
        order = orders[model]
        assert r2 == f"{metrics[keys[model]]['r2_fold_mean_prediction']:.3f}"
        assert solvent == order.index[0] and measured == f"{order.iloc[0]:.2f}"
        assert witness == rank(order) and scores == [f"{v:.2f}" for v in lists[model]]
        assert int(place) == 1 + sum(values > lists[model] for values in lists.values())

    _, rows = table("calisol-r2")
    assert len(rows) == 8
    for model, r2, stats in rows:
        key = keys[model]
        values = pd.read_csv(data / f"calisol_test_{key}.csv")
        y, pred = values.measured_log10_ic_ms_cm, values.predicted_log10_ic_ms_cm
        assert len(y) == 1028 and r2 == f"{1 - ((y - pred)**2).sum()/((y-y.mean())**2).sum():.3f}"
        mean = metrics[key]["r2_per_fold_mean"]
        sd = metrics[key]["r2_per_fold_sd"]
        assert stats == f"${mean:.3f}\\pm{sd:.3f}$"

    header, rows = table("wetlab-predictions")
    labels = header.split("Formulation & Measured & ")[1].split(r"\\")[0].strip().split(" & ")
    assert len(rows) == len(lab) == 9 and sorted(labels) == sorted(keys)
    for solvent, measured, *predicted in rows:
        assert measured == f"{lab.loc[solvent, 'measured_ms_cm']:.2f}"
        assert predicted == [f"{lab.loc[solvent, keys[m] + '_mean_ms_cm']:.2f}" for m in labels]

    _, rows = table("wetlab-folds")
    assert len(rows) == 8
    for model, *ranks in rows:
        groups = folds[folds.model == keys[model]].groupby("fold")
        assert ranks == [rank(lab.loc[g.sort_values('predicted_ms_cm', ascending=False).formulation,
                                      'measured_ms_cm']) for _, g in groups]

    published = pd.read_csv(data / "published_weights.csv").set_index("solvent")
    _, rows = table("wetlab-published")
    assert len(rows) == len(published) + 1
    for i, key in enumerate(["geomix", "smited"]):
        ordered = published.sort_values(key, ascending=False)
        for solvent, measured, *values in rows[:-1]:
            assert measured == f"{published.loc[solvent,'measured']:.2f}"
            assert values[2*i] == f"{published.loc[solvent,key]:.2f}"
            assert int(values[2*i+1]) == ordered.index.get_loc(solvent) + 1
        assert rows[-1][2*i+2] == rank(ordered.measured)
    print("Tables 3 and 15–18 agree with the electrolyte measurements, metrics and rankings.")


if __name__ == "__main__":
    check_audits()
    check_noise()
    check_sampling()
    check_campaigns()
    check_lab()
