"""NEXUS-R stage 1: DEV-only, read-only FRL evidence oracle (no training).

Requires a single immutable FRL version output, including prepared and runs.
No model loading, network, GPU, test scoring, or checkpoint writes.
"""
import argparse
import collections
import hashlib
import json
import math
import random
import re
from pathlib import Path

ARMS = tuple(f"F{i}" for i in range(8))
EXPECTED_N = 1332
NEGATION = re.compile(r"\b(?:not|never|no|neither|nor|nothing|hardly|without)\b|n['’]t\b", re.I)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def key(row):
    return row["id"], row["group"], row["label"]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def stats(records):
    n = len(records)
    if n == 0:
        return {"n": 0}
    f = sum(r["full"] for r in records)
    e = sum(r["empty"] for r in records)
    h = sum(r["full"] and not r["empty"] for r in records)
    d = sum(r["empty"] and not r["full"] for r in records)
    o = sum(r["full"] or r["empty"] for r in records)
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    joint_fo = sum(all(r["full"] or r["empty"] for r in g) for g in groups.values())
    joint_whole = sum(all(r["full"] for r in g) or all(r["empty"] for r in g) for g in groups.values())
    return dict(n=n, full_accuracy=f/n, empty_accuracy=e/n, oracle_accuracy=o/n,
                oracle_gain_over_full=(o-f)/n, oracle_gain_over_empty=(o-e)/n,
                help=h, hurt=d, both_correct=f-h, both_wrong=n-o,
                net_knowledge_effect=(h-d)/n, sentence_groups=len(groups),
                full_joint_accuracy=sum(all(r["full"] for r in g) for g in groups.values())/len(groups),
                empty_joint_accuracy=sum(all(r["empty"] for r in g) for g in groups.values())/len(groups),
                aspect_oracle_joint_accuracy=joint_fo/len(groups),
                sentence_oracle_joint_accuracy=joint_whole/len(groups))


def bootstrap(records, draws=2000):
    """Sentence-cluster percentile intervals, fixed trained seed; exploratory."""
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    values = [(len(g), sum(r["empty"] and not r["full"] for r in g),
               sum(r["full"] and not r["empty"] for r in g)) for g in groups.values()]
    rng = random.Random(11)
    gains = [[], [], []]
    for _ in range(draws):
        v = rng.choices(values, k=len(values))
        n = sum(x[0] for x in v)
        d = sum(x[1] for x in v)
        h = sum(x[2] for x in v)
        for out, value in zip(gains, (d/n, h/n, (h-d)/n)):
            out.append(value)
    return {name: [sorted(values)[int(.025*(draws-1))], sorted(values)[int(.975*(draws-1))]]
            for name, values in zip(("gain_over_full", "gain_over_empty", "net_knowledge_effect"), gains)}


def verify_run(root, arm, frozen):
    folder = root/"runs"/arm
    m = read(folder/"dev_metrics.json")
    p = read(folder/"protocol.json")
    fin = read(folder/"finished.json")
    require(p["study"] == "dev-only" and p["key"] == arm, f"{arm}: wrong protocol")
    require(m["fingerprint"] == p["fingerprint"] == fin["fingerprint"], f"{arm}: fingerprint mismatch")
    require(p["manifest"] == sha(root/"prepared"/"manifest.json"), f"{arm}: wrong manifest")
    require(p["dependency_manifest"] == sha(root/"retrieval_manifest.json"), f"{arm}: wrong retrieval manifest")
    require(p["settings"]["seed"] == 11, f"{arm}: wrong seed")
    require(m["n"] == len(frozen), f"{arm}: wrong n")
    require(sha(folder/"predictions.jsonl") == m["predictions_sha256"], f"{arm}: prediction hash")
    for name in ("best.pt", "last.pt"):
        require(sha(folder/name) == m["checkpoint_hashes"][name], f"{arm}: checkpoint hash")
    for name in ("protocol.json", "finished.json", "interventions.json"):
        require(name in m["diagnostic_hashes"], f"{arm}: missing diagnostic hash {name}")
    for name, digest in m["diagnostic_hashes"].items():
        require(Path(name).name == name and sha(folder/name) == digest, f"{arm}: diagnostic hash {name}")
    pred = rows(folder/"predictions.jsonl")
    require([key(r) for r in pred] == [key(r) for r in frozen], f"{arm}: ordered IDs/group/labels mismatch")
    for r in pred:
        require(r["label"] in (0,1,2) and r["prediction"] in (0,1,2), f"{arm}: invalid class")
        probabilities = r["probabilities"]
        require(len(probabilities)==3 and all(math.isfinite(x) and 0<=x<=1 for x in probabilities)
                and abs(sum(probabilities)-1)<.01, f"{arm}: invalid probabilities")
        require(r["prediction"] == max(range(3),key=lambda j: probabilities[j]), f"{arm}: invalid argmax")
    require(abs(sum(r["prediction"]==r["label"] for r in pred)/len(pred)-m["metrics"]["accuracy"])<1e-8,
            f"{arm}: accuracy mismatch")
    return folder, p, pred


def derive(frozen, pred, trace):
    """Exact binary correctness, not fabricated empty class labels."""
    require(len(frozen)==len(pred)==len(trace), "coverage mismatch")
    require([r["id"] for r in frozen]==[r["id"] for r in trace], "trace alignment mismatch")
    group_labels = collections.defaultdict(set)
    for r in frozen:
        group_labels[r["group"]].add(r["label"])
    confidence = sorted(max(p["probabilities"]) for p in pred)
    low = confidence[len(confidence)//4]  # descriptive, not tuned decision threshold
    result=[]
    for r,p,t in zip(frozen,pred,trace):
        full = p["prediction"]==r["label"]
        help_, hurt = t["help"],t["hurt"]
        require(type(help_) is bool and type(hurt) is bool, "invalid help/hurt type")
        require(not(help_ and hurt) and (not help_ or full) and (not hurt or not full), "inconsistent trace")
        empty=(full and not help_) or hurt
        text=r["text"]
        result.append(dict(id=r["id"], group=r["group"], full=full, empty=empty,
                           confidence=max(p["probabilities"]), low_confidence=max(p["probabilities"])<=low,
                           mixed=len(group_labels[r["group"]])>1, negation=bool(NEGATION.search(text)),
                           covered=t["candidate_count"]>0, active=bool(t["selected"]),
                           text=text, aspect=r.get("aspect",r.get("term",r.get("target"))),
                           nodes=t["nodes"], selected=t["selected"]))
    return result


def audit_template(records, n=150):
    """Deterministic stratified sample; unreviewed, never reported as human judgment."""
    strata=collections.defaultdict(list)
    for r in records:
        strata[(r["full"],r["empty"],r["mixed"],r["negation"])].append(r)
    rng=random.Random(11)
    for v in strata.values():
        rng.shuffle(v)
    selected=[]
    while len(selected)<min(n,len(records)):
        for k in sorted(strata):
            if strata[k] and len(selected)<n:
                selected.append(strata[k].pop())
    fields=("id","group","text","aspect","nodes","selected")
    return [{**{k:r[k] for k in fields}, "relevant_to_aspect":None,
             "polarity_context_correct":None,"supports_decision":None,"annotator":None}
            for r in selected]


def run(root, out):
    manifest=read(root/"prepared"/"manifest.json")
    require(manifest["model_revision"]=="12040accade4e8a0f71eabdb258fecc2e7e948be","backbone mismatch")
    require(manifest["raw_graph_sha256"]=="7d19c6f63f809200a05baf432a66d587cd46d9f91961e2175ffd7dafe7901005","graph mismatch")
    require(sha(root/"prepared"/"dev.jsonl")==manifest["files"]["dev.jsonl"],"frozen dev hash mismatch")
    frozen=rows(root/"prepared"/"dev.jsonl")
    require(len(frozen)==EXPECTED_N and len({r["id"] for r in frozen})==EXPECTED_N,"wrong/duplicate dev rows")
    wave=read(root/"wave_status.json")
    require(set(wave["completed"])==set(ARMS) and not wave["pending"],"FRL wave incomplete")
    report={"scope":"exploratory dev only; seed 11; no learned oracle",
            "source_manifest_sha256":sha(root/"prepared"/"manifest.json"),
            "source_wave_sha256":sha(root/"wave_status.json"), "code_sha256":sha(Path(__file__)),
            "n":len(frozen), "arms":{}, "limitations":[
                "Labels are used by the oracle; ceiling is not deployable accuracy.",
                "Empty-class labels were not saved; exact oracle macro F1 is not identifiable from help/hurt.",
                "Low-confidence quartile uses full-head confidence; not text-head uncertainty.",
                "Subset joint accuracy includes only selected aspects; only overall joint is full-sentence.",
                "No new wrong-graph/polarity-flip inference; requires a separate frozen-checkpoint run.",
                "Audit templates are unreviewed; never count them as human judgments."]}
    inputs={k:verify_run(root,k,frozen) for k in ARMS}
    base=inputs["F0"][2]
    out.mkdir(parents=True,exist_ok=False)
    for arm,(folder,p,pred) in inputs.items():
        trace_path=folder/"evidence_traces.jsonl"
        full=[r["prediction"]==r["label"] for r in pred]
        independent=[dict(group=r["group"],full=f,empty=b["prediction"]==r["label"])
                     for r,f,b in zip(pred,full,base)]
        result={"fingerprint":p["fingerprint"],"arm_spec":p["arm"],
                "independently_trained_F0_vs_full_oracle":stats(independent)}
        if trace_path.exists():
            require("evidence_traces.jsonl" in read(folder/"dev_metrics.json")["diagnostic_hashes"],"unhashed trace")
            rec=derive(frozen,pred,rows(trace_path))
            overall=stats(rec)
            iv=read(folder/"interventions.json")
            for name in ("full","empty"):
                require(abs(overall[name+"_accuracy"]-iv["metrics"][name]["accuracy"])<1e-8,
                        f"{arm}: intervention aggregate mismatch {name}")
            result.update(same_model=overall, cluster_ci95=bootstrap(rec), slices={
                name:stats([r for r in rec if r[name]]) for name in ("mixed","negation","low_confidence","covered","active")
            })
            if arm=="F4":
                dump(out/"audit_template_F4.json",audit_template(rec))
        else:
            result["same_model"]=None
        report["arms"][arm]=result
        print(arm, json.dumps(result.get("same_model"),allow_nan=False),flush=True)
    # Diagnostic threshold, not a significance threshold or model-selection rule.
    report["decision_rule"]={"primary":"F4, predeclared from prior report",
        "minimum_practical_headroom_over_full":.02,
        "interpretation":"Pass means at least 2pp ceiling, not proven learned gain; otherwise investigate difficult slices/retrieval before training."}
    f4=report["arms"]["F4"]["same_model"]
    require(f4 is not None,"missing F4 traces")
    report["primary_headroom_pass"]=f4["oracle_gain_over_full"]>=.02
    dump(out/"oracle_report.json",report)
    print("ORACLE COMPLETE: F4 headroom",f4["oracle_gain_over_full"],"pass",report["primary_headroom_pass"],flush=True)


def self_test():
    f=[dict(id=str(i),group="s",label=0,text="not good",aspect="food") for i in range(4)]
    p=[dict(id=str(i),prediction=0 if i<2 else 1,probabilities=[.8,.1,.1]) for i in range(4)]
    t=[dict(id=str(i),help=i==0,hurt=i==2,candidate_count=1,selected=["x"],nodes=["x"]) for i in range(4)]
    r=derive(f,p,t); s=stats(r)
    assert (s["full_accuracy"],s["empty_accuracy"],s["oracle_accuracy"])==(.5,.5,.75)
    assert s["help"]==s["hurt"]==1 and s["both_wrong"]==1
    assert len(audit_template(r))==4
    try:
        derive(f,p,list(reversed(t)))
    except ValueError:
        pass
    else:
        raise AssertionError("misaligned trace accepted")
    print("SYNTHETIC SELF-TEST PASS (not experimental evidence)")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--reference",type=Path); a.add_argument("--output",type=Path)
    a.add_argument("--self-test",action="store_true")
    args=a.parse_args()
    if args.self_test:
        self_test()
    else:
        require(args.reference is not None and args.output is not None,"reference/output required")
        run(args.reference,args.output)
