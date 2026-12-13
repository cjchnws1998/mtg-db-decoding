"""Train the archived ICDAR2015 Std, PG or TBG recipe."""
import argparse
from pathlib import Path
from mtg.pipeline import MANIFEST, load_config
from mtg.train_exp0 import train


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=[n for n,v in MANIFEST.items() if v["dataset"]=="ic15"],required=True)
    p.add_argument("--data-root")
    p.add_argument("--initial-weights",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke-steps",type=int)
    a=p.parse_args()
    cfg=load_config(a.model,a.data_root)
    if a.initial_weights:
        cfg["model"]["author_checkpoint"]=str(a.initial_weights.resolve())
    a.output.mkdir(parents=True,exist_ok=True)
    state=train(a.output,cfg,resumable=a.smoke_steps is None,calibration_steps=a.smoke_steps)
    if a.smoke_steps:
        print(state)


if __name__=="__main__":
    main()
