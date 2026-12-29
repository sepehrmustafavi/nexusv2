"""NEXUS-R stage 2: frozen-encoder, train-only probes; exploratory DEV diagnostic.
No test reads, fine tuning, checkpoint reuse, HPO, or label-conditioned retrieval.
SenticNet edges are directed semantic links, not typed predicates.
"""
import argparse, hashlib, json, os, random
from collections import deque
from pathlib import Path
import numpy as np

SEED=11
REV="12040accade4e8a0f71eabdb258fecc2e7e948be"
RAW_SHA="7d19c6f63f809200a05baf432a66d587cd46d9f91961e2175ffd7dafe7901005"
MAMS_REV="cddcdb0f423b3fdb2c76b70744737abed3a00d17"
COUNTS={"train":11186,"dev":1332}
POLICY=dict(anchor_cap=4, neighbor_cap=2, min_anchor_cos=.10,
            min_context_cos=.05, max_dep_distance=5, min_neighbor_cos=.10,
            aspect_weight=.55, context_weight=.30, distance_weight=.15,
            neighbor_weight=.5, probe_C=1., bootstrap=2000,
            gate_min_acc=.01, gate_min_macro_f1=.01)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(Path(p).read_text())
def rows(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def write(p,x):
    p=Path(p); q=p.with_suffix(".tmp"); q.write_text(json.dumps(x,indent=2,allow_nan=False)); os.replace(q,p)
def unit(x):
    return x/max(float(np.linalg.norm(x)),1e-8)
def cos(a,b): return float(unit(a)@unit(b))
def validate(ref):
    p=ref/"prepared"; m=load(p/"manifest.json")
    assert m["model_revision"]==REV and m["raw_graph_sha256"]==RAW_SHA
    assert m["raw"]["revision"]==MAMS_REV
    assert m["fields"] and "polarity" in m["fields"]
    for k,h in m["files"].items():
        if k in ("train.jsonl","dev.jsonl") or k.startswith("tokenizer/"):
            assert sha(p/k)==h,k
    for s in COUNTS: assert s+".jsonl" in m["files"]
    out={s:rows(p/(s+".jsonl")) for s in COUNTS}
    for s,rr in out.items():
        assert len(rr)==COUNTS[s] and len({r["id"] for r in rr})==len(rr)
        assert any(r["graph_edges"] for r in rr)
        for r in rr:
            assert any(r["target_mask"]) and r["label"] in (0,1,2)
            assert all(0<=a<len(r["graph_nodes"]) and 0<=b<len(r["graph_nodes"]) for a,b in r["graph_edges"])
    assert not {r["group"] for r in out["train"]}&{r["group"] for r in out["dev"]}
    return p,m,out

def deps(doc, row):
    mapping=[next((i for i,t in enumerate(doc) if t.idx<e and t.idx+len(t)>s),-1)
             if valid else -1 for (s,e),valid in zip(row["offsets"],row["valid"])]
    targets={i for i,v in zip(mapping,row["target_mask"]) if v and i>=0}
    if not targets: raise ValueError("Unaligned target")
    adj=[set() for _ in doc]
    for t in doc: adj[t.i].add(t.head.i); adj[t.head.i].add(t.i)
    dist={i:0 for i in targets}; q=deque(targets)
    while q:
        i=q.popleft()
        for j in adj[i]:
            if j not in dist: dist[j]=dist[i]+1; q.append(j)
    # Conservative heuristic: explicit dependency negation of grounded token or its
    # governor, not automatic polarity reversal. Negated evidence is abstained from.
    neg_heads={t.head.i for t in doc if t.dep_=="neg" or t.lower_ in ("not","n't","never","no")}
    meta=[]
    for node in row["graph_nodes"]:
        ids={mapping[j] for j in node.get("positions",[]) if 0<=j<len(mapping) and mapping[j]>=0}
        neg=any(i in neg_heads or (doc[i].head.i in neg_heads and doc[i].dep_ in ("acomp","attr","advmod","dobj","obj")) for i in ids)
        meta.append((min((dist.get(i,999) for i in ids),default=999),neg))
    return meta

def select(row, hidden, concept_vectors, meta, adaptive):
    nodes=row["graph_nodes"]; q=hidden[np.asarray(row["target_mask"],bool)].mean(0)
    anchors=[]; scores={}
    for i,node in enumerate(nodes):
        ps=node.get("positions",[])
        if not ps: continue
        d,neg=meta[i]; v=concept_vectors[node["concept"]]
        a=cos(q,v); c=cos(hidden[ps].mean(0),v)
        score=.55*a+.30*c+.15/(1+d)
        if adaptive and (neg or d>POLICY["max_dep_distance"] or a<POLICY["min_anchor_cos"] or c<POLICY["min_context_cos"]): continue
        anchors.append(i);scores[i]=score if adaptive else 1.
    anchors.sort(key=lambda i:(-scores[i],i))
    anchors=anchors[:POLICY["anchor_cap"]] if adaptive else anchors
    chosen=set(anchors); provenance={i:i for i in anchors}
    for a in anchors:
        cand=[]
        for i,j in row["graph_edges"]:
            if i!=a or nodes[j].get("positions") or j in chosen: continue
            similarity=cos(q,concept_vectors[nodes[j]["concept"]])
            if not adaptive or similarity>=POLICY["min_neighbor_cos"]:
                cand.append((similarity,j))
        for sc,j in sorted(cand,key=lambda x:(-x[0],x[1]))[:POLICY["neighbor_cap"]]:
            chosen.add(j);provenance[j]=a
            scores[j]=max(.01,sc*POLICY["neighbor_weight"]*scores[a]) if adaptive else 1.
    return sorted(chosen),scores,provenance

def features(row,chosen,scores,vec,fields,relation=True):
    # Equal-sized matched features, real numeric availability, directed source
    # and destination semantic vectors separately; no invented relation type.
    h=len(next(iter(vec.values()))); k=len(fields); d=h+2*k
    if not chosen: return np.zeros(d+2*h+3,np.float32)
    nodes=row["graph_nodes"]; w=np.array([max(.01,scores[i]) for i in chosen],np.float32); w/=w.sum()
    n=np.stack([np.r_[vec[nodes[i]["concept"]],nodes[i]["values"],nodes[i]["available"]] for i in chosen])
    edge=[(i,j) for i,j in row["graph_edges"] if i in chosen and j in chosen]
    src=np.zeros(h,np.float32);dst=src.copy()
    if relation and edge:
        ew=np.asarray([max(.01,scores[i]*scores[j]) for i,j in edge],np.float32); ew/=ew.sum()
        src=ew@np.stack([vec[nodes[i]["concept"]] for i,j in edge])
        dst=ew@np.stack([vec[nodes[j]["concept"]] for i,j in edge])
    return np.r_[w@n,src,dst,np.log1p(len(chosen)),np.log1p(len(edge)) if relation else 0.,float(bool(chosen))].astype(np.float32)

def paired(y,a,b,groups):
    from sklearn.metrics import f1_score
    _,g=np.unique(groups,return_inverse=True)
    cm=np.zeros((g.max()+1,2,3,3),int)
    np.add.at(cm,(g,0,y,a),1);np.add.at(cm,(g,1,y,b),1)
    rng=np.random.default_rng(SEED); n=len(cm)
    def score(c):
        diag=np.diagonal(c,axis1=-2,axis2=-1)
        return diag.sum(-1)/c.sum((-1,-2)), (2*diag/(c.sum(-1)+c.sum(-2)).clip(1)).mean(-1)
    vals=[]
    for _ in range(POLICY["bootstrap"]):
        ac,f=score(cm[rng.integers(n,size=n)].sum(0))
        vals.append([ac[0]-ac[1],f[0]-f[1]])
    return dict(accuracy_delta=float(np.mean(a==y)-np.mean(b==y)),
        macro_f1_delta=float(f1_score(y,a,average="macro",labels=[0,1,2])-f1_score(y,b,average="macro",labels=[0,1,2])),
        ci95=np.percentile(vals,[2.5,97.5],axis=0).T.tolist())

def metric(y,p,groups):
    from sklearn.metrics import f1_score,log_loss
    pred=p.argmax(1); unique=np.unique(groups)
    mixed=[g for g in unique if len(set(y[groups==g]))>1]
    return dict(accuracy=float(np.mean(pred==y)),macro_f1=float(f1_score(y,pred,average="macro",labels=[0,1,2])),
        joint=float(np.mean([np.all(pred[groups==g]==y[groups==g]) for g in unique])),
        mixed_joint=float(np.mean([np.all(pred[groups==g]==y[groups==g]) for g in mixed])) if mixed else None,
        nll=float(log_loss(y,p,labels=[0,1,2])))

def main(ref,out):
    import torch, spacy, sklearn, transformers
    from transformers import AutoModel,AutoTokenizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    assert torch.cuda.is_available(),"GPU required for bounded frozen encoding"
    dev=torch.device("cuda:0");p,m,data=validate(ref)
    out.mkdir(parents=True,exist_ok=False)
    nlp=spacy.load("en_core_web_sm",disable=["ner","lemmatizer","textcat"])
    assert nlp.meta["version"]=="3.8.0"
    tok=AutoTokenizer.from_pretrained(p/"tokenizer",local_files_only=True)
    enc=AutoModel.from_pretrained("distilbert/distilbert-base-uncased",revision=REV).to(dev).eval()
    enc.requires_grad_(False)
    print("VERIFIED FROZEN TRAIN/DEV",COUNTS,flush=True)
    concepts=sorted({n["concept"] for rr in data.values() for r in rr for n in r["graph_nodes"]})
    assert concepts
    vec={}
    with torch.inference_mode():
        for j in range(0,len(concepts),128):
            names=concepts[j:j+128]
            t=tok([x.replace("_"," ") for x in names],padding=True,truncation=True,max_length=32,return_tensors="pt",return_special_tokens_mask=True)
            valid=t.pop("special_tokens_mask").eq(0)&t["attention_mask"].bool()
            z=enc(**{k:v.to(dev) for k,v in t.items()}).last_hidden_state.float().cpu()
            pooled=(z*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
            vec.update({name:unit(v.numpy()) for name,v in zip(names,pooled)})
    report=dict(scope="train-only fixed linear probes; dev-only single seed; oracle non-deployable",policy=POLICY,
        manifest_sha256=sha(p/"manifest.json"),input_hashes={s:sha(p/(s+".jsonl")) for s in COUNTS},
        source_sha256=sha(Path(__file__)),versions=dict(torch=torch.__version__,sklearn=sklearn.__version__,transformers=transformers.__version__,spacy=spacy.__version__,parser=nlp.meta["version"]),
        gpu=torch.cuda.get_device_name(0),concepts=len(concepts))
    features_by={}; trace={}
    for s,rr in data.items():
        xx={k:[] for k in ("text","static","adaptive","no_relation")}; ts=[]
        doc_cache={}
        with torch.inference_mode():
            for j in range(0,len(rr),64):
                batch=rr[j:j+64]; length=max(len(r["input_ids"]) for r in batch)
                ids=torch.full((len(batch),length),tok.pad_token_id,dtype=torch.long,device=dev); mask=torch.zeros_like(ids)
                for i,r in enumerate(batch):
                    n=len(r["input_ids"]);ids[i,:n]=torch.tensor(r["input_ids"],device=dev);mask[i,:n]=1
                hh=enc(input_ids=ids,attention_mask=mask).last_hidden_state.float().cpu().numpy()
                for r,z in zip(batch,hh):
                    z=z[:len(r["input_ids"])]; v=np.asarray(r["valid"],bool); a=np.asarray(r["target_mask"],bool)
                    xx["text"].append(np.r_[unit(z[v].mean(0)),unit(z[a].mean(0))])
                    if r["text"] not in doc_cache: doc_cache[r["text"]]=nlp(r["text"])
                    meta=deps(doc_cache[r["text"]],r)
                    base,bw,_=select(r,z,vec,meta,False)
                    chosen,w,prov=select(r,z,vec,meta,True)
                    xx["static"].append(features(r,base,bw,vec,m["fields"]))
                    xx["adaptive"].append(features(r,chosen,w,vec,m["fields"]))
                    xx["no_relation"].append(features(r,chosen,w,vec,m["fields"],False))
                    ts.append(dict(id=r["id"],group=r["group"],selected=chosen,source_anchors=prov,weights=w,
                        candidates=len(r["graph_nodes"]),static_count=len(base),selected_count=len(chosen),
                        selected_real_edges=sum(a in chosen and b in chosen for a,b in r["graph_edges"]),negated=sum(n for _,n in meta)))
                if j%1024==0: print("ENCODE",s,j,flush=True)
        features_by[s]={k:np.stack(v) for k,v in xx.items()};trace[s]=ts
        report[s+"_coverage"]=dict(n=len(rr),static_nonempty=sum(t["static_count"]>0 for t in ts),adaptive_nonempty=sum(t["selected_count"]>0 for t in ts),selected_real_edges=sum(t["selected_real_edges"] for t in ts),negated_candidates=sum(t["negated"] for t in ts))
    ytr=np.array([r["label"] for r in data["train"]]); y=np.array([r["label"] for r in data["dev"]]); groups=np.array([r["group"] for r in data["dev"]])
    probs={}; models={}
    arms={"text":("text",),"static":("text","static"),"adaptive":("text","adaptive"),"no_relation":("text","no_relation"),"knowledge_only":("adaptive",)}
    for arm,keys in arms.items():
        tr=np.concatenate([features_by["train"][k] for k in keys],1); va=np.concatenate([features_by["dev"][k] for k in keys],1)
        scaler=StandardScaler().fit(tr); clf=LogisticRegression(C=POLICY["probe_C"],max_iter=1000,random_state=SEED).fit(scaler.transform(tr),ytr)
        assert list(clf.classes_)==[0,1,2]
        if np.max(clf.n_iter_)>=1000: raise ValueError("Probe convergence failure")
        probs[arm]=clf.predict_proba(scaler.transform(va));models[arm]=(scaler,clf)
    # Matched same-size donor, different sentence & disjoint concepts. No label use.
    donor=[]; eligible=[]; rs=data["dev"]; sets=[{r["graph_nodes"][i]["concept"] for i in t["selected"]} for r,t in zip(rs,trace["dev"])]
    for i in range(len(rs)):
        candidates=[j for j in range(len(rs)) if groups[j]!=groups[i] and sets[i] and sets[j] and not sets[i]&sets[j] and len(sets[i])==len(sets[j])]
        donor.append(candidates[0] if candidates else i);eligible.append(bool(candidates))
    sc,cl=models["adaptive"]; wrong=np.c_[features_by["dev"]["text"],features_by["dev"]["adaptive"][donor]]
    probs["wrong_donor"]=cl.predict_proba(sc.transform(wrong))
    report["metrics"]={a:metric(y,p,groups) for a,p in probs.items()}
    prediction={k:p.argmax(1) for k,p in probs.items()}
    report["paired"]={k:paired(y,prediction["adaptive"],prediction[k],groups) for k in ("text","static","no_relation")}
    ok=np.array(eligible);report["donor_eligible"]=int(ok.sum())
    report["donor_paired"]=paired(y[ok],prediction["adaptive"][ok],prediction["wrong_donor"][ok],groups[ok]) if ok.any() else None
    text_correct=prediction["text"]==y; graph_correct=prediction["knowledge_only"]==y
    report["oracle_non_deployable"]=dict(accuracy=float(np.mean(text_correct|graph_correct)),rescued=int((~text_correct&graph_correct).sum()),text_errors=int((~text_correct).sum()))
    a=report["paired"]["text"];b=report["paired"]["static"]; d=report["donor_paired"]
    report["go_to_pilot"]=bool(a["accuracy_delta"]>=POLICY["gate_min_acc"] and a["macro_f1_delta"]>=POLICY["gate_min_macro_f1"] and a["ci95"][0][0]>0 and b["accuracy_delta"]>0 and d is not None and d["accuracy_delta"]>0)
    report["decision_rule"]="adaptive vs text >=1pp accuracy and macro F1, accuracy cluster CI lower >0, adaptive beats static and matched unrelated donor in accuracy; otherwise stop. This is diagnostic, not independent proof."
    with (out/"dev_predictions.jsonl").open("w") as f:
        for i,r in enumerate(rs):
            f.write(json.dumps(dict(id=r["id"],group=r["group"],label=r["label"],probabilities={k:p[i].tolist() for k,p in probs.items()},retrieval=trace["dev"][i],donor_id=rs[donor[i]]["id"] if ok[i] else None))+"\n")
    report["prediction_sha256"]=sha(out/"dev_predictions.jsonl"); report["complete"]=True
    write(out/"report.json",report);print("NEXUS-R ORACLE COMPLETE",json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--reference",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.reference,a.out)
