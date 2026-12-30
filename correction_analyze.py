"""Integrity checks and analysis of user-executed correction experiment."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from correction import CONDITIONS,SIZES,SEEDS,SHIFTS,REPAIR_MARGIN
from analyze import bootstrap

def validate(run):
    m=json.loads((run/"manifest.json").read_text())
    assert m["study"]=="temporal_correction_v1"
    for f,h in m["source_sha256"].items():
        assert hashlib.sha256((Path(__file__).resolve().parent/f).read_bytes()).hexdigest()==h, f"Changed source: {f}"
    seeds,sizes,shifts=m["seeds"],m["train_sizes"],m["shift_frames"]
    assert (seeds,sizes,shifts)==(([999],[8],[8]) if m["pilot"] else (SEEDS,SIZES,SHIFTS))
    a=pd.read_csv(run/"audit.csv"); t=pd.read_csv(run/"test_metrics.csv"); tr=pd.read_csv(run/"training.csv",keep_default_na=False)
    specs=json.loads((run/"splits.json").read_text())
    assert len(a)==len(seeds)*sum(sizes)*len(shifts)
    assert len(t)==len(seeds)*len(sizes)*len(shifts)*len(CONDITIONS)*10
    assert len(tr)==len(seeds)*len(sizes)*len(shifts)*len(CONDITIONS)
    assert len(specs)==len(seeds)
    assert not a.duplicated(["seed","train_size","shift_frames","episode"]).any()
    assert not t.duplicated(["seed","train_size","shift_frames","condition","test_episode"]).any()
    assert not tr.duplicated(["seed","train_size","shift_frames","condition"]).any()
    assert np.isfinite(t.normalized_mae).all() and (t.normalized_mae>=0).all()
    for spec in specs:
        seed=spec["seed"];cal=set(spec["calibration"]); train_all=spec["training"]; test=set(spec["test"])
        assert len(cal)==8 and len(train_all)==32 and len(test)==10
        assert cal|set(train_all)|test==set(range(50)) and not(cal&set(train_all) or cal&test or set(train_all)&test)
        for n in sizes:
            train=set(train_all[:n])
            for shift in shifts:
                aa=a[(a.seed==seed)&(a.train_size==n)&(a.shift_frames==shift)]
                tt=t[(t.seed==seed)&(t.train_size==n)&(t.shift_frames==shift)]
                rr=tr[(tr.seed==seed)&(tr.train_size==n)&(tr.shift_frames==shift)].set_index("condition")
                assert set(aa.episode)==train and aa.injected.sum()==n//2
                expected={int(i):v*shift for i,v in spec["injected_signs"].items()}
                assert all(r.injected_shift==expected.get(r.episode,0) for r in aa.itertuples())
                assert np.array_equal(aa.flagged.to_numpy(),(np.abs(aa.estimated_lag-aa.calibration_center)>aa.tolerance).astype(int))
                assert np.array_equal(aa.estimated_shift.to_numpy(),np.rint(aa.calibration_center-aa.estimated_lag).astype(int))
                should_repair=(aa.flagged==1)&(aa.estimated_shift.abs()<=REPAIR_MARGIN)
                assert np.array_equal(aa.applied_offset.to_numpy(),np.where(should_repair,-aa.estimated_shift,0))
                assert np.array_equal(aa.residual_shift_abs_error.to_numpy(),(aa.injected_shift+aa.applied_offset).abs())
                assert np.isfinite(aa[["observed_label_nmae","corrected_label_nmae"]]).all().all()
                for c in CONDITIONS:
                    assert set(tt[tt.condition==c].test_episode)==test
                    ids=list(map(int,rr.loc[c,"selected_episode_ids"].split()))
                    assert set(ids)<=train and len(set(ids))==rr.loc[c,"episodes"]
                    if c=="filtered":assert set(ids)==set(aa[aa.flagged==0].episode)
                    if c in ("clean","corrupted","corrected_full"):assert set(ids)==train
                assert rr.loc["clean","frames"]==rr.loc["corrupted","frames"]==rr.loc["corrected_full","frames"]
                assert rr.loc["filtered","frames"]==rr.loc["random_matched","frames"]==rr.loc["corrected_matched","frames"]
                assert rr.loc["filtered","episodes"]==rr.loc["random_matched","episodes"]==rr.loc["corrected_matched","episodes"]
                assert rr.loc["random_matched","selected_episode_ids"]==rr.loc["corrected_matched","selected_episode_ids"]
                assert rr.loc["random_matched","matched_row_sha256"]==rr.loc["corrected_matched","matched_row_sha256"]!=""
    return m,a,t,tr

def paired(pivot,baseline,method):
    diff=(pivot[baseline]-pivot[method]).to_numpy()
    return {"mean":float(diff.mean()),"bootstrap_95pct":bootstrap(diff),"per_seed":diff.tolist()}

def main():
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);arg=p.parse_args();run=arg.run
    m,a,t,tr=validate(run)
    per=t.groupby(["seed","train_size","shift_frames","condition"],as_index=False).normalized_mae.mean()
    per.to_csv(run/"per_seed.csv",index=False)
    summary={"study":m["study"],"pilot":m["pilot"],"repo":m["repo"],"revision":m["revision"],
             "seeds":m["seeds"],"train_sizes":m["train_sizes"],"shift_frames":m["shift_frames"],
             "episodes":m["episodes"],"frames":m["raw_frames"],"fps":m["fps"],"results":{}}
    lines=["# RobotDataGuard Correction — measured results","", "**"+("PILOT, not final evidence" if m["pilot"] else "Final protocol")+"**","",
           "Real LeRobot numeric demonstrations, 50 episodes / 11,939 recorded frames. Synthetic constant action shifts; no closed-loop task evaluation.","",
           "| Train episodes | Shift | F1 | Applied shift MAE (frames)* | Exact recovery* | Within 1 frame* | Nominal false corrections | Label error before* | Label error after* |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    downstream=["","## Offline normalized action MAE (lower is better)","","| Train episodes | Shift | "+" | ".join(CONDITIONS)+" |","|---:|---:|"+"---:|"*len(CONDITIONS)]
    diffs=["","## Paired differences (positive favors correction)","","| Train episodes | Shift | Corrupted − corrected full | Filtered − corrected full | Random matched − corrected matched |",
           "|---:|---:|---:|---:|---:|"]
    for n in m["train_sizes"]:
        for shift in m["shift_frames"]:
            aa=a[(a.train_size==n)&(a.shift_frames==shift)]
            injected=aa[aa.injected==1];nominal=aa[aa.injected==0]
            pp=per[(per.train_size==n)&(per.shift_frames==shift)]
            pivot=pp.pivot(index="seed",columns="condition",values="normalized_mae")
            pr,re,f1,_=precision_recall_fscore_support(aa.injected,aa.flagged,average="binary",zero_division=0)
            recovery={"precision":float(pr),"recall":float(re),"f1":float(f1),
                "estimated_shift_mae":float(injected.shift_estimation_abs_error.mean()),
                "residual_shift_mae":float(injected.residual_shift_abs_error.mean()),
                "exact_recovery":float((injected.residual_shift_abs_error==0).mean()),
                "within_one_frame":float((injected.residual_shift_abs_error<=1).mean()),
                "nominal_false_correction_rate":float((nominal.applied_offset!=0).mean()),
                "abstentions":int((aa.repair_status=="abstain").sum()),
                "label_nmae_before":float(injected.observed_label_nmae.mean()),
                "label_nmae_after":float(injected.corrected_label_nmae.mean()),
                "nominal_label_nmae_after":float(nominal.corrected_label_nmae.mean())}
            means={c:float(pivot[c].mean()) for c in CONDITIONS}
            comparisons={"corrupted_minus_corrected":paired(pivot,"corrupted","corrected_full"),
                         "filtered_minus_corrected":paired(pivot,"filtered","corrected_full"),
                         "random_minus_corrected_matched":paired(pivot,"random_matched","corrected_matched")}
            summary["results"][f"{n}-{shift}"]={"recovery":recovery,"normalized_mae":means,"paired":comparisons}
            lines.append(f"| {n} | {shift} | {f1:.3f} | {recovery['residual_shift_mae']:.3f} | {recovery['exact_recovery']:.3f} | {recovery['within_one_frame']:.3f} | {recovery['nominal_false_correction_rate']:.3f} | {recovery['label_nmae_before']:.4f} | {recovery['label_nmae_after']:.4f} |")
            downstream.append(f"| {n} | {shift} | "+" | ".join(f"{means[c]:.4f}" for c in CONDITIONS)+" |")
            def cell(d):
                lo,hi=d["bootstrap_95pct"]
                return f"{d['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            diffs.append(f"| {n} | {shift} | "+" | ".join(map(cell,comparisons.values()))+" |")
    lines+=["","* Recovery and label errors are measured only on intentionally corrupted episodes. Nominal false corrections are computed on untouched episodes."]+downstream+diffs
    lines+=["","Intervals are descriptive bootstrap intervals over overlapping matched split seeds. Positive differences favor correction; negative results must be reported. Full correction versus filtering also changes data quantity; matched correction versus matched random removal isolates the correction operation at equal examples.","",
            "![Prediction](prediction.png)","","![Recovery](recovery.png)",""]
    (run/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (run/"RESULTS.md").write_text("\n".join(lines))
    sizes=m["train_sizes"];shifts=m["shift_frames"]
    fig,axs=plt.subplots(1,len(sizes),figsize=(7*len(sizes),4.8),squeeze=False)
    for ax,n in zip(axs[0],sizes):
        for c in CONDITIONS:ax.plot(shifts,[summary["results"][f"{n}-{s}"]["normalized_mae"][c] for s in shifts],marker="o",label=c)
        ax.set(title=f"{n} training episodes",xlabel="Injected shift (frames)",ylabel="Normalized MAE")
        ax.set_xticks(shifts);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(run/"prediction.png",dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,len(sizes),figsize=(6*len(sizes),4.5),squeeze=False)
    for ax,n in zip(axs[0],sizes):
        for k in ["f1","exact_recovery","within_one_frame","nominal_false_correction_rate"]:
            ax.plot(shifts,[summary["results"][f"{n}-{s}"]["recovery"][k] for s in shifts],marker="o",label=k)
        ax.set(title=f"{n} training episodes",xlabel="Injected shift (frames)",ylabel="Fraction",ylim=(-.02,1.05));ax.set_xticks(shifts);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(run/"recovery.png",dpi=150);plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
