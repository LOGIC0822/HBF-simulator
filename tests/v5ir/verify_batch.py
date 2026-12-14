"""Pair identical inputs on the current and a frozen worker. No GPU required."""
import argparse
import csv
from pathlib import Path
import subprocess


def variants():
    # Input layout is v5-worker-1. Adjust only one resource boundary at a time.
    yield "single_use", "direct", {}, ("single_use_rows",)
    yield "warm_weight", "direct", {0:{2:2}}, ("shared_rows",)
    yield "receiver32", "smoke", {12:{2:32}}, ("shared_rows",)
    yield "fill32", "smoke", {12:{3:32}}, ("shared_rows",)
    yield "gpu_one_ticket", "smoke", {8:{2:1}}, ("shared_rows",)
    yield "small_slices", "split", {5:{3:1,4:1,5:1}}, ("shared_rows",)
    yield "sector_packets", "smoke", {4:{8:32}}, ()
    yield "one_sm", "split", {4:{0:1}}, ("shared_rows",)
    yield "one_page", "direct", {12:{0:1,4:4096}}, ("single_use_rows",)
    yield "warm_split", "split", {0:{2:2}}, ("shared_rows",)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","baseline","worker","out"):
        ap.add_argument("--"+arg,type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    results=[]
    for name,source,edits,expected in variants():
        lines=(args.archive/source/"plan.txt").read_text().splitlines()
        if lines[0].split()[0]!="v5-worker-1":
            raise ValueError("expected v5-worker-1")
        for index,changes in edits.items():
            fields=lines[index].split()
            for pos,value in changes.items():
                fields[pos]=str(value)
            lines[index]=" ".join(fields)
        if name=="sector_packets" and lines[4].split()[-2]!="32":
            raise ValueError("incorrect issue packet field")
        dest=args.out/name
        for tag,exe in (("ref",args.baseline),("candidate",args.worker)):
            out=dest/tag
            out.mkdir(parents=True)
            (out/"plan.txt").write_text("\n".join(lines)+"\n")
            with (out/"run.log").open("w") as log:
                subprocess.run([exe.resolve()],cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=90)
        counters={k:int(v) for line in (out/"run.log").read_text().splitlines()
                  if line.startswith("events=") for k,v in (x.split("=") for x in line.split())}
        for counter in expected:
            if not counters[counter]:
                raise AssertionError((name,"missing exercised mechanism",counter))
        if name in ("warm_weight","warm_split","sector_packets") and counters["single_use_rows"]:
            raise AssertionError((name,"unexpected one-use optimization"))
        if name=="sector_packets" and counters["shared_rows"]:
            raise AssertionError("subline accesses were collapsed")
        row={"case":name}
        for f in ("events.csv","summary.csv"):
            row[f]=int((dest/"ref"/f).read_bytes()==(out/f).read_bytes())
        print(row,flush=True)
        results.append(row)
    with (args.out/"comparison.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    if not all(row["events.csv"] and row["summary.csv"] for row in results):
        raise AssertionError("different simulated result")


if __name__=="__main__":
    main()
