#!/usr/bin/env python3
"""Analyse hide_out/study-summary.csv: descriptives, repeated-measures ANOVA, paired t-tests.

    python analyze.py hide_out/study-summary.csv [--measure total_s]

Needs participants who completed every condition (within-subject).
"""
import argparse
import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats


def rm_anova(wide):
    """One-way repeated-measures ANOVA on a participants x conditions table."""
    x = wide.to_numpy(float)
    n, k = x.shape
    grand = x.mean()
    ss_cond = n * ((x.mean(0) - grand) ** 2).sum()
    ss_subj = k * ((x.mean(1) - grand) ** 2).sum()
    ss_err = ((x - grand) ** 2).sum() - ss_cond - ss_subj
    df1, df2 = k - 1, (k - 1) * (n - 1)
    f = (ss_cond / df1) / (ss_err / df2)
    return f, df1, df2, stats.f.sf(f, df1, df2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--measure", default="total_s")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    wide = df.pivot_table(index="participant", columns="condition", values=a.measure, aggfunc="mean").dropna()
    print(f"{len(wide)} participants with all conditions: {list(wide.columns)}\n")
    print(wide.agg(["mean", "std"]).round(2).to_string(), "\n")
    if len(wide) < 3 or wide.shape[1] < 2:
        raise SystemExit("Need at least 3 complete participants and 2 conditions.")
    if wide.shape[1] >= 3:
        f, d1, d2, p = rm_anova(wide)
        print(f"Repeated-measures ANOVA on {a.measure}: F({d1},{d2}) = {f:.2f}, p = {p:.4f}\n")
    pairs = list(itertools.combinations(wide.columns, 2))
    alpha = 0.05 / len(pairs)
    print(f"Paired t-tests (Bonferroni alpha = {alpha:.4f}):")
    for c1, c2 in pairs:
        t, p = stats.ttest_rel(wide[c1], wide[c2])
        d = (wide[c1] - wide[c2]).mean() / ((wide[c1] - wide[c2]).std(ddof=1) or math.inf)
        print(f"  {c1:9s} vs {c2:9s}  t({len(wide) - 1}) = {t:6.2f}  p = {p:.4f}  d = {d:5.2f}  {'*' if p < alpha else ''}")


if __name__ == "__main__":
    main()
