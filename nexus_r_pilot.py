"""NEXUS-R exploratory MAMS pilot. Dev-only, fixed graph/data, independent predictor.
Run: python nexus_r_pilot.py --reference /path/nexus-ge-followup --output /path/nexus-r --minutes 145
No credentials or research data are bundled. See --smoke for offline structural checks.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, random, time
from pathlib import Path
import numpy as np

REV = "12040accade4e8a0f71eabdb258fecc2e7e948be"
RAW_SHA = "7d19c6f63f809200a05baf432a66d587cd46d9f91961e2175ffd7dafe7901005"
MANIFEST_SHA = "f5ff52d6894221a4825ef2589190251e97cad6bcae2bd2622b9fa3181f5f1d59"
E5_FP = "613800ef5fd5d1325dcc8c48934395e68a9509c59b7af7a28c7ca2b49c86530e"
SEED, EPOCHS, BATCH, FOLDS = 11, 3, 16, 3
RATIO, WINDOWS, HASH_DIM = .30, 5, 96
ARMS = ("B0", "B1", "B2", "R1", "R2", "R3")
SETTINGS = dict(seed=SEED, epochs=EPOCHS, batch=BATCH, length=192, rank=8, alpha=16,
                lr=.0001, head_lr=.001, weight_decay=.01, warmup=.06,
                adapter_dropout=.05, precision="fp16", folds=FOLDS,
                evidence_ratio=RATIO, candidate_windows=WINDOWS, ridge=1., hash_dim=HASH_DIM)
def sha(p):
    with open(p,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def rows(p):
    with open(p) as f: return [json.loads(s) for s in f if s.strip()]
def atomic(p, text):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp"); t.write_text(text); os.replace(t,p)
def write(p,x): atomic(p,json.dumps(x,indent=2,allow_nan=False))
def write_rows(p,x): atomic(p,"".join(json.dumps(r,allow_nan=False)+"\n" for r in x))
def key(row): return (row["id"],row["group"],row["label"])
def seed(s):
    random.seed(s); np.random.seed(s); T.manual_seed(s); T.cuda.manual_seed_all(s)
def fold(r): return int(hashlib.sha256(str(r["group"]).encode()).hexdigest()[:16],16)%FOLDS

def candidate_windows(row):
    """Fixed-size contiguous window in non-target WordPiece sequence, with target always retained."""
    pool=[i for i,(v,a) in enumerate(zip(row["valid"],row["target_mask"])) if v and not a]
    target=[i for i,a in enumerate(row["target_mask"]) if a]
    assert target and len(row["input_ids"])==len(row["valid"])==len(row["target_mask"])
    k=max(1,math.ceil(RATIO*len(pool))) if pool else 0
    if not pool: return [()]
    nearest=min(range(len(pool)),key=lambda i:(abs(pool[i]-np.mean(target)),i))
    starts=set(np.linspace(0,len(pool)-k,WINDOWS).round().astype(int).tolist())
    starts.add(max(0,min(len(pool)-k,nearest-k//2)))
    return [tuple(pool[s:s+k]) for s in sorted(starts)]

def view(row, evidence, remove=False):
    """No hidden vectors, original positions, graph attributes, or selector scores reach predictor.
    Raw WordPieces + specials + aspect are compacted in order and re-encoded from scratch."""
    chosen=set(evidence)
    assert all(row["valid"][i] and not row["target_mask"][i] for i in chosen)
    keep=[i for i,(v,a) in enumerate(zip(row["valid"],row["target_mask"]))
          if not v or a or ((i not in chosen) if remove else (i in chosen))]
    return dict(row, input_ids=[row["input_ids"][i] for i in keep],
                target_mask=[row["target_mask"][i] for i in keep],
                valid=[row["valid"][i] for i in keep])
def lexical(row,c):
    x=np.zeros(HASH_DIM+5,np.float32); target=np.flatnonzero(row["target_mask"])
    ids=[row["input_ids"][i] for i in c]
    for t in ids: x[int(t)%HASH_DIM]+=1/max(1,len(ids))
    n=max(1,len(row["input_ids"]))
    if c:
        d=[min(abs(i-j) for j in target) for i in c]
        x[-5:]=[min(d)/n,np.mean(d)/n,np.mean(c)/n,len(c)/n,float(np.mean(c)>np.mean(target))]
    return x
def graph_feature(row,c,nfields):
    """Only real graph nodes/edges from the frozen manifest; no artificial relations.
    ASPECT-neighbor evidence and attribute aggregation, availability-aware."""
    nodes=row["graph_nodes"]; edges=row["graph_edges"]
    cs=set(c); target=set(np.flatnonzero(row["target_mask"]))
    cand={i for i,n in enumerate(nodes) if cs.intersection(n.get("positions",[]))}
    asp={i for i,n in enumerate(nodes) if target.intersection(n.get("positions",[]))}
    adj={i:set() for i in range(len(nodes))}
    for a,b in edges:
        assert 0<=a<len(nodes) and 0<=b<len(nodes)
        adj[a].add(b); adj[b].add(a)
    linked={j for i in cand for j in adj[i]}
    asp_adj={j for i in asp for j in adj[i]}
    def attrs(indices):
        if not indices: return np.zeros(2*nfields,np.float32)
        v=np.asarray([nodes[i]["values"] for i in sorted(indices)],np.float32)
        a=np.asarray([nodes[i]["available"] for i in sorted(indices)],np.float32)
        return np.concatenate([(v*a).sum(0)/a.sum(0).clip(1),a.mean(0)])
    return np.concatenate([np.array([len(cand)/max(1,len(c)),len(linked)/max(1,len(nodes)),
                        len(linked&asp)/max(1,len(asp)),len(cand&asp_adj)/max(1,len(cand)),
                        len(linked&asp_adj)/max(1,len(linked))],np.float32),
                        attrs(cand),attrs(linked)])
def donor_indices(rs):
    # Deterministic cyclic shift across different sentence groups, no labels.
    order=sorted(range(len(rs)),key=lambda i:digest([SEED,str(rs[i]["id"])]))
    lookup={}
    for pos,i in enumerate(order):
        for d in range(1,len(order)):
            j=order[(pos+d)%len(order)]
            if rs[j]["group"]!=rs[i]["group"]: lookup[i]=j; break
        else: raise ValueError("No distinct donor group")
    return lookup

def select_features(rs,arm,nfields):
    candidates=[candidate_windows(r) for r in rs]
    lex=[np.stack([lexical(r,c) for c in cc]) for r,cc in zip(rs,candidates)]
    gs=[np.stack([graph_feature(r,c,nfields) for c in cc]) for r,cc in zip(rs,candidates)]
    donor=donor_indices(rs) if arm=="R3" else {}
    out=[]
    for i,(x,g) in enumerate(zip(lex,gs)):
        if arm=="R1": g=np.zeros_like(g)
        elif arm=="R3":
            d=gs[donor[i]]
            g=d[np.arange(len(g))*len(d)//len(g)]
        out.append(np.concatenate([x,g],1))
    return candidates,out
def center(x): return x-x.mean(0,keepdims=True)
def fit_selector(features,utility):
    # Train-only normalized, within-example ranking regression.
    x=np.concatenate([center(f) for f in features]).astype(np.float64)
    y=np.concatenate([u-u.mean() for u in utility]).astype(np.float64)
    scale=np.maximum(x.std(0),.05); z=x/scale
    w=np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@y)
    return w,scale
def pick(features,w,scale): return [int(np.argmax(center(x)/scale@w)) for x in features]

def smoke():
    r=dict(id="a",group="g",label=1,input_ids=[101,11,12,13,14,15,102],
           valid=[False,True,True,True,True,True,False],target_mask=[False,False,True,False,False,False,False],
           graph_nodes=[dict(positions=[2],values=[1.],available=[1.]),dict(positions=[3],values=[-.5],available=[1.])],
           graph_edges=[[0,1]])
    cs=candidate_windows(r); assert all(len(c)==2 and 2 not in c for c in cs)
    for c in cs:
        v=view(r,c); assert len(v["input_ids"])==5 and sum(v["target_mask"])==1
        assert set(v["input_ids"])=={101,102,12,*[r["input_ids"][i] for i in c]}
        assert set(view(r,c,True)["input_ids"])&{r["input_ids"][i] for i in c}==set()
    rr=[r,dict(r,id="b",group="h",graph_nodes=[],graph_edges=[])]
    _,f1=select_features(rr,"R1",1); _,f2=select_features(rr,"R2",1); _,f3=select_features(rr,"R3",1)
    assert np.all(f1[0][:,HASH_DIM+5:]==0) and np.any(f2[0]!=f1[0])
    assert np.array_equal(f3[0][:,HASH_DIM+5:],f1[0][:,HASH_DIM+5:])
    assert np.array_equal(f3[0][:,:HASH_DIM+5],f2[0][:,:HASH_DIM+5])
    u=[np.arange(len(f)) for f in f2]; w,s=fit_selector(f2,u); assert all(0<=i<len(f2[j]) for j,i in enumerate(pick(f2,w,s)))
    assert fold(r)==fold(dict(r,id="other"))
    print("SMOKE PASS: budgets, aspect retention, raw-token bottleneck, real/zero/donor graph, ranking, group folds",flush=True)

def validate_reference(ref):
    p=ref/"prepared"; m=load(p/"manifest.json")
    assert sha(p/"manifest.json")==MANIFEST_SHA,"Wrong frozen manifest"
    assert m["model_revision"]==REV and m["raw_graph_sha256"]==RAW_SHA
    assert all(m["stats"][s]["with_edges"]>0 for s in ("train","dev","test"))
    for f,h in m["files"].items(): assert sha(p/f)==h,f
    train,dev=rows(p/"train.jsonl"),rows(p/"dev.jsonl")
    assert len(train)==m["stats"]["train"]["rows"] and len(dev)==1332==m["stats"]["dev"]["rows"]
    assert len(set(r["id"] for r in train+dev))==len(train)+len(dev)
    assert not ({r["group"] for r in train}&{r["group"] for r in dev})
    old=ref/"runs/E5"; protocol=load(old/"protocol.json"); met=load(old/"dev_metrics.json")
    assert met["fingerprint"]==protocol["fingerprint"]==E5_FP and protocol["manifest"]==MANIFEST_SHA
    assert met["split"]=="dev" and met["n"]==len(dev)
    for f,h in met["hashes"].items(): assert sha(old/f)==h,"Invalid E5 "+f
    assert [key(r) for r in rows(old/"predictions.jsonl")]==[key(r) for r in dev]
    print("VERIFIED frozen train/dev:",len(train),len(dev),"E5 validated, test unscored",flush=True)
    return m,train,dev,met

# The GPU dependencies are loaded only after pure structural smoke/preflight.
def gpu_imports():
    global T, nn, F, AutoModel, get_peft_model, LoraConfig, schedule, f1_score, precision_score, recall_score
    import torch as T
    from torch import nn
    from torch.nn import functional as F
    from transformers import AutoModel, get_linear_schedule_with_warmup as schedule
    from peft import get_peft_model,LoraConfig
    from sklearn.metrics import f1_score,precision_score,recall_score

def make_model():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            base=AutoModel.from_pretrained("distilbert/distilbert-base-uncased",revision=REV)
            self.base=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
                        target_modules=["q_lin","v_lin"],bias="none"))
            self.head=nn.Sequential(nn.Linear(base.config.hidden_size*2,64),nn.LayerNorm(64),nn.Linear(64,3))
        def forward(self,input_ids,attention_mask,target_mask,valid):
            h=self.base(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state.float()
            def pool(m): return (h*m[:,:,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)
            return self.head(T.cat([pool(valid),pool(target_mask)],1))
    return Model().cuda()
def batch(rr):
    n=max(len(r["input_ids"]) for r in rr)
    ids=T.zeros((len(rr),n),dtype=T.long); att=T.zeros_like(ids); tar=T.zeros_like(ids); valid=T.zeros_like(ids)
    for i,r in enumerate(rr):
        k=len(r["input_ids"]); ids[i,:k]=T.tensor(r["input_ids"]); att[i,:k]=1
        tar[i,:k]=T.tensor(r["target_mask"]); valid[i,:k]=T.tensor(r["valid"])
    return [v.cuda(non_blocking=True) for v in (ids,att,tar,valid)]
def train_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
def restore(model,state):
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert set(params)==set(state)
    with T.no_grad():
        for n,p in params.items(): p.copy_(state[n])
def save_pt(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(".tmp"); T.save(x,t); os.replace(t,p)
def rng(): return (random.getstate(),np.random.get_state(),T.get_rng_state(),T.cuda.get_rng_state_all())
def set_rng(r): random.setstate(r[0]); np.random.set_state(r[1]); T.set_rng_state(r[2]); T.cuda.set_rng_state_all(r[3])
def logits(model,rr,deadline=None):
    model.eval(); allz=[]
    with T.no_grad():
        for i in range(0,len(rr),BATCH):
            if deadline and time.monotonic()>deadline: raise Paused()
            with T.autocast("cuda",dtype=T.float16): z=model(*batch(rr[i:i+BATCH]))
            allz.append(z.float().cpu().numpy())
    return np.concatenate(allz)
def probs(z):
    v=np.exp(z-z.max(1,keepdims=True)); return v/v.sum(1,keepdims=True)
def metrics(rr,z):
    p=probs(z); yt=np.array([r["label"] for r in rr]); yp=p.argmax(1); groups={}; labels={}
    for r,a,b in zip(rr,yt,yp):
        groups.setdefault(r["group"],[]).append(a==b); labels.setdefault(r["group"],set()).add(int(a))
    mixed=[all(groups[g]) for g in groups if len(labels[g])>1]
    return dict(n=len(rr),accuracy=float(np.mean(yt==yp)),macro_f1=float(f1_score(yt,yp,labels=[0,1,2],average="macro",zero_division=0)),
                macro_precision=float(precision_score(yt,yp,labels=[0,1,2],average="macro",zero_division=0)),
                macro_recall=float(recall_score(yt,yp,labels=[0,1,2],average="macro",zero_division=0)),
                sentence_joint_accuracy=float(np.mean([all(v) for v in groups.values()])),
                mixed_sentence_joint_accuracy=float(np.mean(mixed)) if mixed else None)
class Paused(Exception): pass

def train_model(name,rr,valid,out,deadline,identity):
    folder=out/name; folder.mkdir(parents=True,exist_ok=True)
    stamp=digest(dict(identity=identity,name=name,train=[(r["id"],r["input_ids"]) for r in rr],
                      val=[(r["id"],r["input_ids"]) for r in valid]))
    pr=folder/"protocol.json"
    if pr.exists(): assert load(pr)["fingerprint"]==stamp,"Resume fingerprint mismatch"
    else: write(pr,dict(fingerprint=stamp,settings=SETTINGS,n_train=len(rr),n_val=len(valid)))
    seed(SEED); raw=make_model(); model=nn.DataParallel(raw) if T.cuda.device_count()>1 else raw
    base=[p for n,p in raw.named_parameters() if n.startswith("base.") and p.requires_grad]
    opt=T.optim.AdamW([dict(params=base,lr=SETTINGS["lr"]),dict(params=raw.head.parameters(),lr=SETTINGS["head_lr"],weight_decay=0.)],weight_decay=.01)
    orders=[]
    for e in range(EPOCHS):
        ix=list(range(len(rr))); random.Random(SEED+100003*e).shuffle(ix); orders.append(ix)
    total=math.ceil(len(rr)/BATCH)*EPOCHS; sch=schedule(opt,int(total*.06),total)
    scaler=T.amp.GradScaler("cuda")
    s=dict(epoch=0,next_batch=0,steps=0,best=-1.,elapsed=0.,history=[])
    last=folder/"last.pt"; best=folder/"best.pt"
    if last.exists():
        a=T.load(last,map_location="cpu",weights_only=False); assert a["fingerprint"]==stamp
        restore(raw,a["weights"]);opt.load_state_dict(a["opt"]);sch.load_state_dict(a["sch"]);scaler.load_state_dict(a["scaler"]);s=a["state"];set_rng(a["rng"])
    initial=s["elapsed"]; start=time.monotonic()
    def checkpoint():
        s["elapsed"]=initial+time.monotonic()-start
        save_pt(last,dict(fingerprint=stamp,weights=train_state(raw),opt=opt.state_dict(),sch=sch.state_dict(),scaler=scaler.state_dict(),state=s,rng=rng()))
        write(folder/"progress.json",s)
    # OOF: no validation on held-out fold; use last epoch, preventing score leakage.
    while s["epoch"]<EPOCHS:
        e=s["epoch"]; order=orders[e]; count=math.ceil(len(order)/BATCH)
        for j in range(s["next_batch"],count):
            if time.monotonic()>deadline: checkpoint(); raise Paused()
            br=[rr[k] for k in order[j*BATCH:(j+1)*BATCH]]
            model.train(); opt.zero_grad(set_to_none=True)
            with T.autocast("cuda",dtype=T.float16):
                z=model(*batch(br)); loss=F.cross_entropy(z.float(),T.tensor([r["label"] for r in br],device="cuda"))
            if not T.isfinite(loss): raise FloatingPointError(name)
            scaler.scale(loss).backward(); scaler.unscale_(opt); T.nn.utils.clip_grad_norm_(raw.parameters(),1.)
            prev=scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale()>=prev: sch.step()
            s["next_batch"]=j+1; s["steps"]+=1
            if s["steps"]%50==0: checkpoint()
        if valid:
            try: score=metrics(valid,logits(model,valid,deadline))["macro_f1"]
            except Paused: checkpoint(); raise
        else: score=float(e) # last epoch for teachers; no held-out labels
        s["history"].append(dict(epoch=e+1,score=score))
        if score>s["best"]:
            s["best"]=score; save_pt(best,dict(fingerprint=stamp,weights=train_state(raw),epoch=e+1))
        s.update(epoch=e+1,next_batch=0); checkpoint(); print(name,s["history"][-1],flush=True)
    b=T.load(best,map_location="cpu",weights_only=False); assert b["fingerprint"]==stamp
    restore(raw,b["weights"])
    finished=dict(fingerprint=stamp,checkpoint_hashes={p.name:sha(p) for p in (best,last)},training_seconds=s["elapsed"],
                  trainable_parameters=sum(p.numel() for p in raw.parameters() if p.requires_grad),
                  total_parameters=sum(p.numel() for p in raw.parameters()),gpu_count=T.cuda.device_count())
    write(folder/"finished.json",finished)
    return model,finished

def evidence_scores(model,rr,deadline):
    result=[]
    # Batch outer blocks to bound memory and avoid any gold labels in the utility.
    for j in range(0,len(rr),64):
        if time.monotonic()>deadline: raise Paused()
        part=rr[j:j+64]; full=probs(logits(model,part,deadline))
        candidates=[candidate_windows(r) for r in part]
        retained=[view(r,c) for r,cc in zip(part,candidates) for c in cc]
        removed=[view(r,c,True) for r,cc in zip(part,candidates) for c in cc]
        keep=probs(logits(model,retained,deadline)); drop=probs(logits(model,removed,deadline))
        q=0
        for r,cc,p in zip(part,candidates,full):
            y=int(p.argmax()); k=keep[q:q+len(cc),y]; d=drop[q:q+len(cc),y];q+=len(cc)
            # retention + change due to deletion; predicted class, not true label.
            result.append(dict(id=r["id"],retention=k.tolist(),utility=(k-d).tolist()))
    return result
def cache_scores(p,model,rr,deadline,model_fp):
    meta=p.with_suffix(".meta.json")
    if p.exists() and meta.exists():
        a=load(meta); assert a==dict(fingerprint=model_fp,sha256=sha(p))
        data=rows(p); assert [r["id"] for r in data]==[r["id"] for r in rr]; return data
    data=evidence_scores(model,rr,deadline); write_rows(p,data); write(meta,dict(fingerprint=model_fp,sha256=sha(p)))
    return data
def prediction_records(rs,z):
    return [dict(id=r["id"],group=r["group"],label=r["label"],logits=a.tolist(),probabilities=p.tolist(),prediction=int(p.argmax()))
            for r,a,p in zip(rs,z,probs(z))]
def explain(model,dev,cs,picks,deadline):
    selected=[cc[j] for cc,j in zip(cs,picks)]
    chosen=[view(r,c) for r,c in zip(dev,selected)]
    z=logits(model,chosen,deadline); p=probs(z); y=p.argmax(1); ix=np.arange(len(y))
    # Exogenous fixed predictor on full/keep/drop/equal-budget random. These are
    # diagnostic distribution shifts, NOT cross-family proof of causal attribution.
    full=probs(logits(model,dev,deadline))
    removed=probs(logits(model,[view(r,c,True) for r,c in zip(dev,selected)],deadline))
    rnd=[]
    for r,c in zip(dev,selected):
        pool=[i for i,(v,a) in enumerate(zip(r["valid"],r["target_mask"])) if v and not a]
        rnd.append(tuple(sorted(random.Random(digest([SEED,r["id"],"random-evidence"])).sample(pool,len(c)))))
    random_keep=probs(logits(model,[view(r,c) for r,c in zip(dev,rnd)],deadline))
    # Leave-one-token-out attribution vs paired two-token perturbation on retained input.
    single=[(i,t) for i,(r,c) in enumerate(zip(dev,selected)) for t in c[:2]]
    alone=probs(logits(model,[view(dev[i],tuple(v for v in selected[i] if v!=t)) for i,t in single],deadline)) if single else np.empty((0,3))
    attr={}
    for (i,t),a in zip(single,alone): attr.setdefault(i,[]).append(float(p[i,y[i]]-a[y[i]]))
    eligible=[i for i,c in enumerate(selected) if len(c)>=2]
    two=probs(logits(model,[view(dev[i],selected[i][2:]) for i in eligible],deadline)) if eligible else np.empty((0,3))
    inf=[(sum(attr[i])-(p[i,y[i]]-a[y[i]]))**2 for i,a in zip(eligible,two)]
    traces=[dict(id=r["id"],selected_positions=list(c),offsets=[r["offsets"][t] for t in c],
                 prediction=int(y[i]),full_probability=float(full[i,y[i]]),kept_probability=float(p[i,y[i]]),
                 removed_probability=float(removed[i,y[i]]),random_kept_probability=float(random_keep[i,y[i]]))
            for i,(r,c) in enumerate(zip(dev,selected))]
    expl=dict(n=len(dev),sufficiency_full_minus_keep=float(np.mean(full[ix,y]-p[ix,y])),
              comprehensiveness_full_minus_drop=float(np.mean(full[ix,y]-removed[ix,y])),
              random_keep_gap=float(np.mean(p[ix,y]-random_keep[ix,y])),
              infidelity_two_token_proxy=float(np.mean(inf)) if inf else None,infidelity_n=len(inf),
              prediction_class="fixed class of rationale prediction",scope="frozen predictor input perturbations; OOD caveat")
    return z,expl,traces

def complete_arm(out,arm,dev,z,training,expl=None,traces=None,extra=None):
    folder=out/"reports"/arm; folder.mkdir(parents=True,exist_ok=True)
    write_rows(folder/"predictions.jsonl",prediction_records(dev,z))
    if traces is not None: write_rows(folder/"rationales.jsonl",traces)
    if expl is not None: write(folder/"explanation.json",expl)
    report=dict(metrics=metrics(dev,z),training=training,split="dev",prediction_sha256=sha(folder/"predictions.jsonl"),extra=extra or {})
    write(folder/"result.json",report);print("COMPLETE",arm,report["metrics"],flush=True)
    return report
def previously_complete(out,arm,dev):
    folder=out/"reports"/arm
    if not (folder/"result.json").exists(): return None
    r=load(folder/"result.json"); assert sha(folder/"predictions.jsonl")==r["prediction_sha256"]
    assert [key(x) for x in rows(folder/"predictions.jsonl")]==[key(x) for x in dev]
    return r
def paired(a,b,dev,draws=2000):
    ap=np.array([r["prediction"] for r in a]); bp=np.array([r["prediction"] for r in b]); y=np.array([r["label"] for r in dev])
    g={}
    for i,r in enumerate(dev):g.setdefault(r["group"],[]).append(i)
    groups=list(g.values()); rng=np.random.default_rng(SEED); vals=[]
    def f(ix,x): return f1_score(y[ix],x[ix],labels=[0,1,2],average="macro",zero_division=0)
    for _ in range(draws):
        ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]); vals.append(f(ix,ap)-f(ix,bp))
    ix=np.arange(len(y)); return dict(delta=float(f(ix,ap)-f(ix,bp)),ci95=np.quantile(vals,[.025,.975]).tolist(),draws=draws,unit="sentence group",exploratory=True)
def free(model):
    del model; gc.collect(); T.cuda.empty_cache()

def run(ref,out,minutes):
    smoke(); m,train,dev,old=validate_reference(ref)
    gpu_imports(); assert T.cuda.is_available(),"GPU required"
    import transformers,peft,sklearn
    out.mkdir(parents=True,exist_ok=True)
    identity=dict(manifest=MANIFEST_SHA,code=sha(Path(__file__)),settings=SETTINGS,split="dev",reference=E5_FP,
                  runtime=dict(torch=T.__version__,transformers=transformers.__version__,peft=peft.__version__,
                               numpy=np.__version__,sklearn=sklearn.__version__,gpu=[T.cuda.get_device_name(i) for i in range(T.cuda.device_count())]))
    print("TRAINING PROTOCOL",identity,flush=True)
    proto=out/"protocol.json"
    if proto.exists(): assert load(proto)==identity,"Campaign fingerprint mismatch"
    else: write(proto,identity)
    deadline=time.monotonic()+(minutes-12)*60
    done={}
    def status():
        write(out/"wave_status.json",dict(completed=list(done),pending=[a for a in ARMS if a not in done],split="dev",protocol_sha256=sha(proto)))
    for a in ARMS:
        r=previously_complete(out,a,dev)
        if r:
            if a=="B2": assert r["training"]["fingerprint"]==E5_FP
            else:
                modeldir=out/"models"/("B0" if a=="B0" else a)
                for f,h in r["training"]["checkpoint_hashes"].items(): assert sha(modeldir/f)==h
            done[a]=r
    status()
    try:
        # B2 is a verified historical dev comparator, not a predicted or fabricated new run.
        if "B2" not in done:
            predictions=rows(ref/"runs/E5/predictions.jsonl")
            z=np.asarray([r["logits"] for r in predictions]); computed=metrics(dev,z)
            assert abs(computed["macro_f1"]-old["metrics"]["macro_f1"])<1e-8
            done["B2"]=complete_arm(out,"B2",dev,z,dict(fingerprint=E5_FP,reused=True,source="GE E5 version 390796643",hashes=old["hashes"]),
                                     extra={"explanation_metrics_not_comparable_to_token_diagnostics":True})
            status()
        if set(done)==set(ARMS): return summarize(out,dev,done)
        # B0 is also the full teacher used ONLY for validation candidates; training candidates
        # are exclusively scored by held-out group folds below.
        model,training=train_model("B0",train,dev,out/"models",deadline,identity)
        if "B0" not in done: done["B0"]=complete_arm(out,"B0",dev,logits(model,dev,deadline),training);status()
        dev_scores=cache_scores(out/"cache/dev_teacher.jsonl",model,dev,deadline,training["checkpoint_hashes"]["best.pt"])
        del model;gc.collect();T.cuda.empty_cache()
        indexed={}
        for f in range(FOLDS):
            fit=[r for r in train if fold(r)!=f]; held=[r for r in train if fold(r)==f]
            assert fit and held and not ({r["group"] for r in fit}&{r["group"] for r in held})
            model,training=train_model("teacher_fold"+str(f),fit,[],out/"models",deadline,identity)
            sc=cache_scores(out/("cache/oof_"+str(f)+".jsonl"),model,held,deadline,training["checkpoint_hashes"]["best.pt"])
            for r in sc:
                assert r["id"] not in indexed; indexed[r["id"]]=r
            del model;gc.collect();T.cuda.empty_cache()
        assert len(indexed)==len(train)
        tr_scores=[indexed[r["id"]] for r in train]
        for arm in ("B1","R1","R2","R3"):
            if arm in done: continue
            if time.monotonic()>deadline: raise Paused()
            if arm=="B1":
                tc=[candidate_windows(r) for r in train]; dc=[candidate_windows(r) for r in dev]
                ti=[int(np.argmax(s["retention"])) for s in tr_scores]; di=[int(np.argmax(s["retention"])) for s in dev_scores]
                selector={"kind":"FRESH-inspired retention-ranking, not an exact reproduction"}
            else:
                tc,tf=select_features(train,arm,len(m["fields"]));dc,df=select_features(dev,arm,len(m["fields"]))
                u=[np.array(s["utility"]) for s in tr_scores]
                assert all(len(a)==len(b) for a,b in zip(tf,u))
                w,scale=fit_selector(tf,u); ti=pick(tf,w,scale);di=pick(df,w,scale)
                selector={"kind":"OOF utility regression; within-example centered features",
                          "weights":w.tolist(),"scale":scale.tolist(),"graph":arm}
            write(out/"selectors"/(arm+".json"),selector)
            tr=[view(r,c[j]) for r,c,j in zip(train,tc,ti)]; dv=[view(r,c[j]) for r,c,j in zip(dev,dc,di)]
            model,training=train_model(arm,tr,dv,out/"models",deadline,dict(identity,selector=sha(out/"selectors"/(arm+".json"))))
            z,expl,traces=explain(model,dev,dc,di,deadline)
            extra={}
            if arm=="R2":
                # Control interventions with same frozen selector weights and predictor.
                _,zero=select_features(dev,"R1",len(m["fields"]));_,wrong=select_features(dev,"R3",len(m["fields"]))
                for kind,feat in [("zero_knowledge",zero),("wrong_knowledge",wrong)]:
                    choices=pick(feat,w,scale); view_rows=[view(r,c[j]) for r,c,j in zip(dev,dc,choices)]
                    extra[kind]=dict(metrics=metrics(dev,logits(model,view_rows,deadline)),changed_rationales=int(sum(a!=b for a,b in zip(di,choices))))
            done[arm]=complete_arm(out,arm,dev,z,training,expl,traces,extra);status()
            del model;gc.collect();T.cuda.empty_cache()
    except Paused:
        print("SAFE PAUSE: resume exact prior output, no test scoring",flush=True)
    status()
    if set(done)==set(ARMS): summarize(out,dev,done)

def summarize(out,dev,done):
    ps={a:rows(out/"reports"/a/"predictions.jsonl") for a in ARMS}
    comps={f"{a}_vs_{b}":paired(ps[a],ps[b],dev) for a,b in [("R1","B0"),("R1","B1"),("R2","R1"),("R2","R3"),("R2","B2")]}
    write(out/"summary.json",dict(results={a:done[a]["metrics"] for a in ARMS},paired_bootstrap=comps,
         caveat="One seed, reused dev, overlapping pilot decisions. No claim of superiority or confirmatory statistics."))
    print("ALL SIX CONFIGURATIONS COMPLETE (DEV ONLY)",flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--reference",type=Path);p.add_argument("--output",type=Path);p.add_argument("--minutes",type=int,default=145);p.add_argument("--smoke",action="store_true");p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    if a.smoke: return smoke()
    assert a.reference and a.output and 15<=a.minutes<=145
    if a.preflight: return validate_reference(a.reference)
    run(a.reference,a.output,a.minutes)
if __name__=="__main__": main()
