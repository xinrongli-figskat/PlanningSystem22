"""Validate public CT pedicle localization and F4 without constructing a screw."""
import argparse
from pathlib import Path

from planning.public_trial import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True,help="JSON pilot manifest")
    parser.add_argument("--cache",type=Path,required=True,help="root of extracted official members and independent bone labels")
    parser.add_argument("--output",type=Path,required=True,help="new trial directory; existing paths are rejected")
    parser.add_argument("--offset-mm",type=float,default=2.,help="reference anterior/posterior plane offset")
    parser.add_argument("--step-mm",type=float,default=.5,help="reference axial sampling step")
    args=parser.parse_args()
    if min(args.step_mm,args.offset_mm)<=0:
        parser.error("positive distances required")
    sides,f4=run(args.manifest,args.cache,args.output,args.offset_mm,args.step_mm)
    print("Baseline sides:",sum(r["mode"]=="baseline" for r in sides),
          "Seeded sides:",sum(r["mode"]=="reference_initial" for r in sides),
          "F4 levels:",len(f4), "Results:",args.output)


if __name__=="__main__":
    main()

