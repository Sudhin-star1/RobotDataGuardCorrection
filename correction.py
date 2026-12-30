"""Blind realignment of synthetic action time shifts in real robot recordings."""
import argparse, json, hashlib, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow
import sklearn
from experiment import (load_episodes, split, shifted, alignment_lag, calibrate,
    examples, concat_examples, fit_predict, evaluate, write_csv, SEEDS, SHIFTS,
    EXPECTED, REPO, REVISION, EPOCHS, LAG_MAX, MARGIN, HISTORY)

SIZES = [8, 32]
REPAIR_MARGIN = 20
CONDITIONS = ["persistence","clean","corrupted","filtered","random_matched","corrected_full","corrected_matched"]
SOURCE_FILES = ["fetch_data.py","experiment.py","correction.py","correction_analyze.py","analyze.py","test_correction.py","requirements.txt"]

def central(ep, offset=0):
    """Crop both streams to support every possible correction without wrap or padding."""
    s,a=ep
    assert len(s)==len(a) and abs(offset)<=REPAIR_MARGIN
    i=np.arange(REPAIR_MARGIN,len(s)-REPAIR_MARGIN)
    assert len(i)>HISTORY
    return s[i].copy(),a[i+offset].copy()

def repair(ep, center, tolerance):
    """Only sees observed state/actions and calibration constants, never clean labels."""
    lag=alignment_lag(ep)
    estimated_shift=int(np.rint(center-lag))
    flagged=abs(lag-center)>tolerance
    if not flagged:
        applied=0; status="unchanged"
    elif abs(estimated_shift)>REPAIR_MARGIN:
        applied=0; status="abstain"
    else:
        # observed action[t] = original action[t + injected_shift].
        # Recover original action[t] by looking at observed action[t - estimated_shift].
        applied=-estimated_shift; status="corrected"
    return central(ep,applied),lag,estimated_shift,applied,flagged,status

def nested_corruptions(train,seed):
    """Exactly half corrupted in each nested sample, with balanced signs."""
    rng=np.random.default_rng(seed+100)
    signs={}
    for subset in (train[:8],train[8:]):
        chosen=rng.choice(subset,len(subset)//2,replace=False)
        for j,i in enumerate(chosen):signs[int(i)]=-1 if j%2==0 else 1
    return signs

def take(group, indices):
    return tuple(a[indices] for a in group)

def normalized_action_difference(a,b,scale):
    return float(np.mean(np.abs(a-b)/scale))

def run(episodes,names,out,pilot):
    seeds=[999] if pilot else SEEDS
    sizes=[8] if pilot else SIZES
    shifts=[8] if pilot else SHIFTS
    audits=[]; metrics=[]; training=[]; specs=[]
    for seed in seeds:
        cal,train_all,test=split(episodes,seed)
        assert not(set(cal)&set(train_all) or set(cal)&set(test) or set(train_all)&set(test))
        center,tol,scale,lags=calibrate(episodes,cal)
        signs=nested_corruptions(train_all,seed)
        # Same central support for all methods, including clean/test.
        clean_test={i:central(shifted(episodes[i],0)) for i in test}
        testparts=[(i,examples(clean_test[i])) for i in test]
        testarray=concat_examples(clean_test,test)
        specs.append({"seed":seed,"calibration":cal,"training":train_all,"test":test,
                      "calibration_lags":lags,"lag_center":center,"lag_tolerance":tol,
                      "action_scale":scale.tolist(),"injected_signs":{str(i):v for i,v in signs.items()}})
        for size in sizes:
            train=train_all[:size]
            clean={i:central(shifted(episodes[i],0)) for i in train}
            clean_group=concat_examples(clean,train)
            clean_pred,clean_epochs=fit_predict(clean_group,testarray,scale,seed)
            for severity in shifts:
                observed={i:shifted(episodes[i],signs.get(i,0)*severity) for i in train}
                dirty={i:central(observed[i]) for i in train}
                fixed={};keep=[]
                for i in train:
                    fixed[i],lag,estimated,applied,flagged,status=repair(observed[i],center,tol)
                    if not flagged:keep.append(i)
                    # The nominal original data and injected shift are used ONLY here for evaluation.
                    true_shift=signs.get(i,0)*severity
                    old=normalized_action_difference(dirty[i][1],clean[i][1],scale)
                    new=normalized_action_difference(fixed[i][1],clean[i][1],scale)
                    audits.append({"seed":seed,"train_size":size,"shift_frames":severity,"episode":i,
                         "injected_shift":true_shift,"injected":int(true_shift!=0),"estimated_lag":lag,
                         "estimated_shift":estimated,"applied_offset":applied,"flagged":int(flagged),
                         "repair_status":status,"calibration_center":center,"tolerance":tol,
                         "shift_estimation_abs_error":abs(estimated-true_shift),
                         "residual_shift_abs_error":abs(true_shift+applied),
                         "observed_label_nmae":old,"corrected_label_nmae":new})
                if not keep:
                    raise RuntimeError(f"Zero retained episodes: seed={seed}, size={size}, shift={severity}. Report this as a limitation; do not silently tune.")
                dirty_group=concat_examples(dirty,train)
                fixed_group=concat_examples(fixed,train)
                assert len(dirty_group[0])==len(fixed_group[0])==len(clean_group[0])
                # Random matched and corrected matched use precisely the same episode IDs AND rows.
                rng=np.random.default_rng(seed*37+size*101+severity)
                random_ids=[int(i) for i in rng.choice(train,len(keep),replace=False)]
                filter_group=concat_examples(dirty,keep)
                rand_dirty=concat_examples(dirty,random_ids)
                rand_fixed=concat_examples(fixed,random_ids)
                assert len(rand_dirty[0])==len(rand_fixed[0])
                n=min(len(filter_group[0]),len(rand_dirty[0]))
                ix=rng.choice(len(rand_dirty[0]),n,replace=False)
                fx=rng.choice(len(filter_group[0]),n,replace=False)
                groups={"corrupted":(train,dirty_group),
                        "filtered":(keep,take(filter_group,fx)),
                        "random_matched":(random_ids,take(rand_dirty,ix)),
                        "corrected_full":(train,fixed_group),
                        "corrected_matched":(random_ids,take(rand_fixed,ix))}
                assert np.array_equal(groups["random_matched"][1][0],groups["corrected_matched"][1][0])
                models={"persistence":(testarray[2],0,[],0),
                        "clean":(clean_pred,clean_epochs,train,len(clean_group[0]))}
                for name,(ids,g) in groups.items():
                    pred,epochs=fit_predict(g,testarray,scale,seed)
                    models[name]=(pred,epochs,ids,len(g[0]))
                # Preserve matched-row indices for reproducibility (hash, not raw data).
                row_hash=hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest()
                for name,(pred,epochs,ids,count) in models.items():
                    for r in evaluate(pred,testparts,scale,seed,severity,name):
                        metrics.append({"train_size":size,**r})
                    training.append({"seed":seed,"train_size":size,"shift_frames":severity,
                         "condition":name,"episodes":len(ids),"frames":count,"epochs":epochs,
                         "selected_episode_ids":" ".join(map(str,ids)),
                         "matched_row_sha256":row_hash if name in ("random_matched","corrected_matched") else ""})
                print(f"seed={seed} train={size} shift={severity} retained={len(keep)} matched_rows={n}",flush=True)
    write_csv(out/"audit.csv",audits)
    write_csv(out/"test_metrics.csv",metrics)
    write_csv(out/"training.csv",training)
    (out/"splits.json").write_text(json.dumps(specs,indent=2)+"\n")
    manifest={"study":"temporal_correction_v1","pilot":pilot,"repo":REPO,"revision":REVISION,"dataset_sha256":EXPECTED,
              "joint_names":names,"seeds":seeds,"train_sizes":sizes,"shift_frames":shifts,"fps":30,
              "episodes":50,"raw_frames":11939,"calibration_episodes":8,"test_episodes":10,
              "corrupt_fraction":.5,"initial_margin":MARGIN,"repair_margin":REPAIR_MARGIN,
              "lag_max":LAG_MAX,"epochs":EPOCHS,"python":sys.version,"numpy":np.__version__,
              "pandas":pd.__version__,"pyarrow":pyarrow.__version__,"sklearn":sklearn.__version__,
              "platform":platform.platform(),"source_sha256":{
                  f:hashlib.sha256((Path(__file__).resolve().parent/f).read_bytes()).hexdigest() for f in SOURCE_FILES}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--pilot",action="store_true")
    a=p.parse_args();episodes,names=load_episodes()
    a.out.mkdir(parents=True,exist_ok=False)
    run(episodes,names,a.out,a.pilot)
if __name__=="__main__":main()
