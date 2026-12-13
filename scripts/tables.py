"""Compute validation selections, interface AUCs and paired result tables."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, ttest_rel


def read(paths):
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)


def interface_table(rows, select):
    features = ("T_mean", "T_max", "T_p90")
    if not select:
        features += ("P_min", "P_relative_depth", "gap_height_ratio")
    rows = [r for r in rows if r["label"] in ("correct", "wrong")]
    for dataset in (("ic15",) if select else ("ic15", "totaltext", "pooled")):
        subset = [r for r in rows if dataset == "pooled" or r["dataset"] == dataset]
        good = np.array([r["label"] == "correct" for r in subset])
        for feature in features:
            x = np.array([float(r[feature]) for r in subset])
            if select:
                choices = []
                for cut in np.append(np.unique(x), np.nextafter(x.max(), np.inf)):
                    c, w = sum((x >= cut) & good), sum((x >= cut) & ~good)
                    choices.append((c-w, c, cut, w))
                objective, c, cut, w = max(choices)
                print(dataset, feature, f"{cut:.4f}", c, w, objective, sep=",")
            else:
                n, m = sum(good), sum(~good)
                auc = (sum(rankdata(x)[good])-n*(n+1)/2)/(n*m)
                print(dataset, feature, n, m, f"{auc:.9f}", sep=",")


def paired(rows, select):
    groups = defaultdict(dict)
    for row in rows:
        if row["model"] == "mean":
            continue
        if select and row.get("split") != "val":
            raise ValueError("Selection requires validation predictions")
        label = row.get("configuration") or row.get("config") or f'{row["scan"]}={row["value"]}'
        if row.get("a_min") and label == "M+TG":
            label += " area=" + row["a_min"]
        if row["model"] in groups[label]:
            raise ValueError("Duplicate model/configuration row")
        groups[label][row["model"]] = [float(row[k]) for k in "PRH"]
    names = list(next(iter(groups.values())))
    if any(set(group) != set(names) for group in groups.values()):
        raise ValueError("Configurations need identical model sets")
    ref = groups.get("B*")
    print("configuration,n,P_pct,R_pct,H_pct,delta_mean_pp,delta_min_pp,delta_max_pp,t,p")
    ranks = []
    for label, group in groups.items():
        x = np.array([group[n] for n in names])
        p,r,h = 100*x.mean(0)
        stats = []
        if ref is not None and label != "B*":
            y = np.array([ref[n][2] for n in names])
            delta = 100*(x[:,2]-y)
            t,pval = ttest_rel(x[:,2],y) if len(x)>1 and not select else (float("nan"),float("nan"))
            stats = [delta.mean(),delta.min(),delta.max(),t,pval]
        print(label,len(names),p,r,h,*stats,sep=",")
        ranks.append((h,label))
    if select:
        print("selected",max(ranks,key=lambda v:(v[0],v[1]=="B*"))[1],sep=",")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("auc","select-gate","stats","select"))
    p.add_argument("csv", type=Path, nargs="+")
    p.add_argument("--std", action="store_true")
    a = p.parse_args()
    rows=list(read(a.csv))
    if a.std:
        manifest=json.loads(Path("configs/models.json").read_text())
        rows=[r for r in rows if manifest.get(r["model"],{}).get("head")=="Std"]
    if a.action in ("auc","select-gate"):
        interface_table(rows,a.action=="select-gate")
    else:
        paired(rows,a.action=="select")


if __name__=="__main__":
    main()
