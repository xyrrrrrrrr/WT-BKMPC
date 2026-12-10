"""Refine two final oscillator figures from archived data only."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures import plot_results as publication
from figures.style import apply_style

SIM = Path(__file__).resolve().parents[1]
DATA = SIM / "results/final_noise"


def main():
    summary = json.loads((DATA/"experiment_b_summary.json").read_text(encoding="utf8"))
    apply_style(plt)
    qa = {}
    publication.propagation_figure(qa, target_coverage=.80)
    old_read, old_meta, old_save = publication.read, publication.meta, publication.savefig

    def source_read(name):
        import csv
        path=DATA/("experiment_b.csv" if name=="stress.csv" else name)
        with path.open(encoding="utf8",newline="") as file:
            return list(csv.DictReader(file))

    def source_meta(name):
        path=DATA/("experiment_b_summary.json" if name=="stress_summary.json" else name)
        return json.loads(path.read_text(encoding="utf8"))

    def export(figure, name, checks, **kwargs):
        # Retain actual positive noise-driven costs throughout the full tail.
        axis=figure.axes[1]
        for line in axis.lines:
            if len(line.get_ydata()) == 64:
                rows=source_read("stress.csv")
                if line is axis.lines[0]:
                    line.set_ydata([float(r["cost"]) for r in rows])
                    break
        costs=np.array([float(r["cost"]) for r in source_read("stress.csv")])
        positive=costs[costs>0]
        floor=min(1e-6, float(positive.min())*.45)
        axis.set_ylim(bottom=floor)
        figure.set_size_inches(7.1,2.65)
        old_save(figure,name,checks,**kwargs)
        checks[name]["stage_axis_floor"]=floor

    try:
        publication.read,publication.meta,publication.savefig=source_read,source_meta,export
        publication.stress_figure(qa)
    finally:
        publication.read,publication.meta,publication.savefig=old_read,old_meta,old_save
    result=dict(figures=qa,pass_all=all(r["pass"] for r in qa.values()),
                propagation_source="results/propagation_raw.csv",
                stress_source="results/final_noise/experiment_b.csv")
    (DATA/"figure_qa.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    old=json.loads((SIM/"results/figure_qa.json").read_text(encoding="utf8"))
    old["figures"].update(qa)
    old["pass_all"]=bool(result["pass_all"])
    (SIM/"results/figure_qa.json").write_text(json.dumps(old,indent=2)+"\n",encoding="utf8")
    if not result["pass_all"]:
        raise RuntimeError("Final figure QA failed")
    print(json.dumps({name:r["pass"] for name,r in qa.items()},indent=2))


if __name__=="__main__":
    main()
