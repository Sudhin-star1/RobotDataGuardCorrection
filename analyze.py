"""Validate experiment integrity and write an evidence-backed report, plots, and JSON."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from experiment import CONDITIONS, SEEDS, SHIFTS

def validate(run):
    m=json.loads((run/"manifest.json").read_text())
    for name,h in m["source_sha256"].items():
        assert hashlib.sha256((Path(__file__).resolve().parent/name).read_bytes()).hexdigest()==h, f"Source changed: {name}"
    seeds=m["seeds"];shifts=m["shift_frames"]
    assert (seeds==[999] and shifts==[8]) if m["pilot"] else (seeds==SEEDS and shifts==SHIFTS)
    a=pd.read_csv(run/"audit.csv");t=pd.read_csv(run/"test_metrics.csv");tr=pd.read_csv(run/"training.csv",keep_default_na=False)
    splits=json.loads((run/"splits.json").read_text())
    assert len(a)==len(seeds)*len(shifts)*32
    assert len(t)==len(seeds)*len(shifts)*5*10
    assert len(tr)==len(seeds)*len(shifts)*5
    assert not a.duplicated(["seed","shift_frames","episode"]).any()
    assert not t.duplicated(["seed","shift_frames","condition","test_episode"]).any()
    assert not tr.duplicated(["seed","shift_frames","condition"]).any()
    assert np.isfinite(t.normalized_mae).all() and (t.normalized_mae>=0).all()
    assert len(splits)==len(seeds)
    for spec in splits:
        seed=spec["seed"]; cal=set(spec["calibration"]); train=set(spec["training"]); test=set(spec["test"])
        assert len(cal)==8 and len(train)==32 and len(test)==10 and cal|train|test==set(range(50))
        assert not(cal&train or cal&test or train&test)
        for shift in shifts:
            aa=a[(a.seed==seed)&(a.shift_frames==shift)]
            tt=t[(t.seed==seed)&(t.shift_frames==shift)]
            rr=tr[(tr.seed==seed)&(tr.shift_frames==shift)].set_index("condition")
            assert set(aa.episode)==train and set(aa[aa.injected==1].episode)==set(spec["injected_ids"])
            assert aa.injected.sum()==16 and set(aa.injected_shift)<=set([-shift,0,shift])
            assert np.array_equal(aa.flagged.to_numpy(),(np.abs(aa.estimated_lag-aa.calibration_center)>aa.tolerance).astype(int))
            for name in CONDITIONS:
                assert set(tt[tt.condition==name].test_episode)==test
                ids=set(map(int,rr.loc[name,"selected_episode_ids"].split()))
                assert ids<=train and len(ids)==rr.loc[name,"episodes"]
                if name=="filtered": assert ids==set(aa[aa.flagged==0].episode)
            assert rr.loc["clean","frames"]==rr.loc["corrupted","frames"]
            assert rr.loc["filtered","frames"]==rr.loc["random_matched","frames"]
            assert rr.loc["filtered","episodes"]==rr.loc["random_matched","episodes"]
    return m,a,t,tr

def bootstrap(d):
    arr=np.array(d,dtype=float)
    rng=np.random.default_rng(313)
    means=arr[rng.integers(0,len(arr),(10000,len(arr)))].mean(axis=1)
    return [float(np.quantile(means,.025)),float(np.quantile(means,.975))]

def main():
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);args=p.parse_args();run=args.run
    m,a,t,tr=validate(run)
    per=t.groupby(["seed","shift_frames","condition"],as_index=False).normalized_mae.mean()
    per.to_csv(run/"per_seed.csv",index=False)
    summary={"pilot":m["pilot"],"repo":m["repo"],"revision":m["revision"],"episodes":m["episodes"],"frames":m["raw_frames"],
             "seeds":m["seeds"],"fps":m["fps"],"results":{}}
    lines=["# RobotDataGuard — measured results","","**"+("PILOT — not final evidence" if m["pilot"] else "Final protocol") +"**","",
           "Dataset: "+m["repo"]+" at revision `"+m["revision"]+"`. 50 real recorded episodes (11,939 frames).",
           "Only joint-state/action streams were used. Corruptions were injected in copies of training episodes only. Test labels are untouched recorded actions.","",
           "| Shift (frames) | Precision | Recall | F1 | Persistence | Clean | Corrupted | Filtered | Random matched |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for shift in m["shift_frames"]:
        aa=a[a.shift_frames==shift]; pp=per[per.shift_frames==shift]
        det=precision_recall_fscore_support(aa.injected,aa.flagged,average="binary",zero_division=0)
        means={k:float(pp[pp.condition==k].normalized_mae.mean()) for k in CONDITIONS}
        pivot=pp.pivot(index="seed",columns="condition",values="normalized_mae")
        diff=(pivot["random_matched"]-pivot["filtered"]).to_numpy()
        diff_dirty=(pivot["corrupted"]-pivot["filtered"]).to_numpy()
        vals={"detection":{"precision":float(det[0]),"recall":float(det[1]),"f1":float(det[2]),
                           "flagged":int(aa.flagged.sum()),"injected":int(aa.injected.sum()),
                           "episodes_audited":len(aa)},
              "normalized_mae":means,
              "random_minus_filtered":{"mean":float(diff.mean()),"bootstrap_95pct":bootstrap(diff),"per_seed":diff.tolist()},
              "corrupted_minus_filtered":{"mean":float(diff_dirty.mean()),"bootstrap_95pct":bootstrap(diff_dirty),"per_seed":diff_dirty.tolist()},
              "mean_matched_training_rows":float(tr[(tr.shift_frames==shift)&(tr.condition=="filtered")].frames.mean())}
        summary["results"][str(shift)]=vals
        lines.append(f"| {shift} | {det[0]:.3f} | {det[1]:.3f} | {det[2]:.3f} | "+" | ".join(f"{means[k]:.4f}" for k in CONDITIONS)+" |")
    lines+=["","Lower normalized MAE is better. Each held-out episode has equal weight within a seed; each seed has equal weight. Detection scores pool injected episode labels across the matched splits.","",
            "## Primary comparison: filtered vs matched random removal","","Positive random-minus-filtered means filtering improved the offline prediction metric.","","| Shift | Mean difference | Descriptive bootstrap 95% interval |","|---:|---:|---:|"]
    for k,v in summary["results"].items():
        d=v["random_minus_filtered"];lo,hi=d["bootstrap_95pct"]
        lines.append(f"| {k} | {d['mean']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines+=["","Bootstrap intervals are descriptive across overlapping episode splits, not independent population confidence intervals. No claim about physical task success, VLA performance, or real-world fault prevalence is supported.","",
            "![Prediction error](prediction.png)","","![Detection metrics](detection.png)",""]
    (run/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (run/"RESULTS.md").write_text("\n".join(lines))
    x=m["shift_frames"]
    fig,ax=plt.subplots(figsize=(8,4.6))
    for k in CONDITIONS:
        y=[summary["results"][str(s)]["normalized_mae"][k] for s in x]
        ax.plot(x,y,marker="o",label=k)
    ax.set(xlabel="Absolute injected action shift (frames at 30 Hz)",ylabel="Episode-weighted normalized action MAE (lower is better)",title="Held-out offline prediction error")
    ax.set_xticks(x);ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(run/"prediction.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.4))
    for k in ["precision","recall","f1"]:
        ax.plot(x,[summary["results"][str(s)]["detection"][k] for s in x],marker="o",label=k)
    ax.set(xlabel="Absolute injected action shift (frames at 30 Hz)",ylabel="Detection metric",ylim=(-.02,1.05),title="Episode-level temporal corruption detection")
    ax.set_xticks(x);ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(run/"detection.png",dpi=180);plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
