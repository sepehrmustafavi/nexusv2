"""Exploratory dev-only follow-up. No test evaluation or reuse of old weights."""
import copy, hashlib, json, time, gc, shutil, random, argparse
from pathlib import Path
from dataclasses import replace
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from nexus import absa_pilot as P
from nexus.absa_plan import PLAN, SETTINGS as S, batches
from nexus.absa_model import ABSA, masked_softmax, supcon
from nexus.model import mean_pool
from nexus.util import *
from rl_model import EvidenceModel, ARMS
KEYS=tuple(ARMS)
SPEC={k:dict(retrieval=k in ("R2","R3","R4","R5","R6"),selection=ARMS[k]) for k in KEYS}
EXT_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OLD_SHA="7ef7e134ffa3452566664de2deaa01868c3edca5d5022e285e4254c2d8db262d"
OLD_KEYS=()
def parse_rows(data,nlp):
    cache={}
    out={}
    for split,rows in data.items():
        out[split]=[]
        for r in rows:
            text=r['text']
            if text not in cache:
                doc=nlp(text); cache[text]=[(t.idx,t.idx+len(t),t.head.i,t.dep_) for t in doc]
            words=cache[text]
            r=copy.deepcopy(r)
            mapping=[next((j for j,(a,b,_,_) in enumerate(words) if a<e and b>s),-1) if v else -1 for (s,e),v in zip(r['offsets'],r['valid'])]
            adj=[set() for _ in words]
            for j,(_,_,h,_) in enumerate(words):
                adj[j].add(h); adj[h].add(j)
            targets={j for j,v in zip(mapping,r['target_mask']) if v and j>=0}
            if not targets: raise ValueError('Unaligned target')
            dist={j:0 for j in targets}; queue=deque(targets)
            while queue:
                j=queue.popleft()
                for h in adj[j]:
                    if h not in dist: dist[h]=dist[j]+1; queue.append(h)
            r['dep_edges']=[(i,j) for i,a in enumerate(mapping) if a>=0 for j,b in enumerate(mapping) if b>=0 and (a==b or b in adj[a])]
            r['real_dep_edges']=sum(1 for i,j in r['dep_edges'] if mapping[i]!=mapping[j])
            r['aligned_tokens']=sum(j>=0 for j in mapping)
            nodes=r['graph_nodes']; grounded=[]
            for j,node in enumerate(nodes):
                ids=[mapping[p] for p in node.get('positions',[]) if 0<=p<len(mapping) and mapping[p]>=0]
                if ids: grounded.append((min(dist.get(w,999) for w in ids),j))
            anchors={j for _,j in sorted(grounded)[:4]}
            selected=anchors|{b for a,b in r['graph_edges'] if a in anchors and not nodes[b].get('positions')}
            r['selected_nodes']=sorted(selected)
            out[split].append(r)
    return out
def rerank(rows):
    out=[]
    for row in rows:
        r=dict(row); ids=r['selected_nodes']; m={old:new for new,old in enumerate(ids)}
        r['graph_nodes']=[row['graph_nodes'][i] for i in ids]
        r['graph_edges']=[(m[a],m[b]) for a,b in row['graph_edges'] if a in m and b in m]
        out.append(r)
    return out
class Batch(P.Batch):
    def __call__(self,rows,device):
        b=super().__call__(rows,device); t=b['valid'].shape[1]
        a=torch.zeros(len(rows),t,t,dtype=torch.bool,device=device)
        donor=[]; eligible=[]
        concepts=[{n['concept'] for n in r['graph_nodes']} for r in rows]
        for i,r in enumerate(rows):
            for j,k in r['dep_edges']: a[i,j,k]=True
            # Only observed different-aspect evidence or disjoint different-sentence evidence.
            allowed=[j for j,s in enumerate(rows) if j!=i and concepts[j] and concepts[i] and not concepts[i]&concepts[j]]
            allowed.sort(key=lambda j:(rows[j]['group']!=r['group'],j))
            donor.append(allowed[0] if allowed else i); eligible.append(bool(allowed))
        a |= torch.diag_embed(b['valid'])
        b.update(dep_adj=a,donor=torch.tensor(donor,device=device),negative_valid=torch.tensor(eligible,device=device))
        links=torch.zeros(len(rows),b["graph_present"].size(1),t)
        for i,r in enumerate(rows):
            for j,node in enumerate(r["graph_nodes"]):
                for p in node.get("positions",[]):
                    if 0<=p<t and r["valid"][p]: links[i,j,p]=1
        b["links"]=F.normalize(links.to(device),p=1,dim=-1)
        return b

def build(key,m,device):
    arm=PLAN["B1"] if key=="R0" else PLAN["A6"]
    return EvidenceModel(AutoModel.from_pretrained("distilbert/distilbert-base-uncased",revision=m["model_revision"]),arm,S,len(m["fields"]),key).to(device)
def objective(o,b,arm,key):
    return F.cross_entropy(o["logits"],b["labels"]) if key=="R0" else o["loss"]

@torch.no_grad()
def evaluate(model,rows,collate,device,folder):
    model.eval()
    import time
    variants=["full","empty","no_edges","polarity_shuffle","top_deleted","random_deleted","top_retained"]
    zs={v:[] for v in variants}; traces=[]; times=[]
    for j in range(0,len(rows),S["batch"]):
        rr=rows[j:j+S["batch"]]; b=collate(rr,device)
        torch.cuda.synchronize(); start=time.monotonic()
        with torch.autocast("cuda",dtype=torch.float16):
            o=model(b)
        torch.cuda.synchronize(); times.append(time.monotonic()-start)
        full=o["logits"]; zs["full"].extend(full.cpu().tolist())
        if model.mode=="text": continue
        mask=o["selected"]; n=mask.shape[1]; weights=o["alpha"]
        top=weights.masked_fill(~mask,-1).argmax(-1)
        top_mask=F.one_hot(top,n).bool() & mask
        rnd=torch.Generator(device=device); rnd.manual_seed(110000+j)
        r=torch.rand(mask.shape,generator=rnd,device=device).masked_fill(~mask,-1).argmax(-1)
        random_mask=F.one_hot(r,n).bool() & mask
        # Intervene on the candidates selected by the full policy; freeze the
        # selection scope, then permit the same learned policy to re-run.
        vals={}
        with torch.autocast("cuda",dtype=torch.float16):
            for v,keep,iv in [("empty",torch.zeros_like(mask),None),("no_edges",mask,"no_edges"),
                              ("polarity_shuffle",mask,"polarity_shuffle"),
                              ("top_deleted",mask&~top_mask,None),("random_deleted",mask&~random_mask,None),
                              ("top_retained",top_mask,None)]:
                vals[v]=model(b,keep=keep,intervention=iv)["logits"]
                zs[v].extend(vals[v].cpu().tolist())
        pred=full.argmax(-1)
        for i,row in enumerate(rr):
            k=int(pred[i]); y=int(row["label"])
            traces.append(dict(id=row["id"],selected=[row["graph_nodes"][a]["concept"] for a in range(len(row["graph_nodes"])) if mask[i,a]],
                 weights=weights[i,:len(row["graph_nodes"])].tolist(), reliability=float(o["reliability"][i]),
                 sufficiency_gap=float(full[i,k]-vals["top_retained"][i,k]),
                 top_deletion_gap=float(full[i,k]-vals["top_deleted"][i,k]),
                 random_deletion_gap=float(full[i,k]-vals["random_deleted"][i,k]),
                 help=bool(pred[i]==y and vals["empty"][i].argmax()!=y),hurt=bool(pred[i]!=y and vals["empty"][i].argmax()==y)))
    result,p=P.metrics(rows,zs["full"])
    preds=[dict(id=r["id"],group=r["group"],label=r["label"],logits=z,probabilities=pp.tolist(),prediction=int(pp.argmax())) for r,z,pp in zip(rows,zs["full"],p)]
    report=dict(metrics={v:P.metrics(rows,z)[0] for v,z in zs.items() if z},cached_forward_ms_per_sample=1000*sum(times)/len(rows))
    if traces:
        for k in ("help","hurt","sufficiency_gap","top_deletion_gap","random_deletion_gap","reliability"):
            report[k]=float(np.mean([r[k] for r in traces]))
        report["mean_selected"]=float(np.mean([len(r["selected"]) for r in traces]))
        report["abstain_rate"]=float(np.mean([not r["selected"] for r in traces]))
        write_jsonl(folder/"evidence_traces.jsonl",traces)
    write_json(folder/"interventions.json",report)
    return result,preds,traces
def run_one(key,root,m,data,deadline,device):
    arm=PLAN["B1"] if key=="R0" else PLAN["A6"]; folder=root/"runs"/key; folder.mkdir(parents=True,exist_ok=True)
    protocol=dict(key=key,arm=SPEC[key],study="dev-only",extension=EXT_SHA, model_code=sha256(Path(__file__).with_name("rl_model.py")),dependency_manifest=sha256(root/"retrieval_manifest.json"),settings=S,manifest=sha256(root/"prepared"/"manifest.json"),source=source_hash(),
                  packages=environment()["packages"],gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu")
    fp=digest(protocol); protocol["fingerprint"]=fp
    if (folder/"protocol.json").exists():
        if read_json(folder/"protocol.json")!=protocol: raise ValueError("Resume fingerprint mismatch "+key)
    else: write_json(folder/"protocol.json",protocol)
    if (folder/"dev_metrics.json").exists():
        result=read_json(folder/"dev_metrics.json")
        if result["fingerprint"]!=fp or sha256(folder/"predictions.jsonl")!=result["predictions_sha256"]: raise ValueError("Invalid completed output")
        for name in ("best.pt","last.pt"):
            if not (folder/name).exists() or sha256(folder/name)!=result["checkpoint_hashes"][name]: raise ValueError("Missing/corrupt checkpoint")
        saved_rows=read_jsonl(folder/"predictions.jsonl")
        if [(r["id"],r["group"],r["label"]) for r in saved_rows]!=[(r["id"],r["group"],r["label"]) for r in data["dev"]]: raise ValueError("Prediction split mismatch")
        return True
    if key in OLD_KEYS: raise ValueError("Completed original arm missing; never retrain "+key)
    seed_all(S["seed"])
    model=build(key,m,device); tok=AutoTokenizer.from_pretrained(root/"prepared"/"tokenizer",local_files_only=True)
    collate=Batch(tok,len(m["fields"]))
    groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")],lr=S["lr"]),
            dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")],lr=S["head_lr"],weight_decay=0.)]
    opt=torch.optim.AdamW(groups,weight_decay=S["weight_decay"])
    all_batches=[list(batches(data["train"],S["batch"],S["seed"]+100003*e)) for e in range(S["epochs"])]
    total=sum(map(len,all_batches)); schedule=get_linear_schedule_with_warmup(opt,int(total*S["warmup"]),total)
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    state=dict(epoch=0,next_batch=0,steps=0,best=-1.,history=[],elapsed=0.)
    if (folder/"last.pt").exists():
        saved=torch.load(folder/"last.pt",map_location="cpu",weights_only=False)
        if saved["fingerprint"]!=fp: raise ValueError("Wrong checkpoint")
        model.restore_trainable(saved["model"]); opt.load_state_dict(saved["optimizer"]); schedule.load_state_dict(saved["scheduler"]); scaler.load_state_dict(saved["scaler"]); state=saved["state"]; restore_rng(saved["rng"])
    base=state["elapsed"]; start=time.monotonic()
    def checkpoint():
        state["elapsed"]=base+time.monotonic()-start
        save_torch(folder/"last.pt",dict(fingerprint=fp,model=model.trainable_state(),optimizer=opt.state_dict(),scheduler=schedule.state_dict(),scaler=scaler.state_dict(),state=state,rng=rng_state()))
        write_json(folder/"progress.json",state)
    while state["epoch"]<S["epochs"]:
        e=state["epoch"]
        for j in range(state["next_batch"],len(all_batches[e])):
            if time.monotonic()>deadline: checkpoint(); return False
            model.train(); opt.zero_grad(set_to_none=True)
            rows=[data["train"][i] for i in all_batches[e][j]]; batch=collate(rows,device)
            with torch.autocast("cuda",dtype=torch.float16,enabled=device.type=="cuda"):
                out=model(batch); loss=objective(out,batch,arm,key)
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite objective")
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            previous=scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale()>=previous: schedule.step()
            state["steps"]+=1; state["next_batch"]=j+1
            if state["steps"]%S["checkpoint_steps"]==0: checkpoint()
        if time.monotonic()>deadline: checkpoint(); return False
        rng=rng_state(); result,_,_=P.evaluate(model,data["dev"],collate,device); restore_rng(rng)
        from sklearn.metrics import f1_score
        score=result.get("macro_f1",result.get("f1_macro"))
        if score is None: raise ValueError("Invalid metrics schema")
        state["history"].append(dict(epoch=e+1,validation=result))
        if score>state["best"]:
            state["best"]=score
            save_torch(folder/"best.pt",dict(fingerprint=fp,model=model.trainable_state(),epoch=e+1,validation=result))
        state.update(epoch=e+1,next_batch=0); checkpoint(); print(key,state["history"][-1],flush=True)
    write_json(folder/"finished.json",dict(fingerprint=fp,**state,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),total_parameters=sum(p.numel() for p in model.parameters())))
    if time.monotonic()>deadline: return False
    best=torch.load(folder/"best.pt",map_location="cpu",weights_only=False)
    if best["fingerprint"]!=fp: raise ValueError("Wrong best checkpoint")
    model.restore_trainable(best["model"])
    result,preds,traces=evaluate(model,data["dev"],collate,device,folder)
    write_jsonl(folder/"predictions.jsonl",preds)
    write_json(folder/"dev_metrics.json",dict(fingerprint=fp,metrics=result,n=len(preds),predictions_sha256=sha256(folder/"predictions.jsonl"),checkpoint_hashes={n:sha256(folder/n) for n in ("best.pt","last.pt")}))
    print("FINAL",key,result,flush=True)
    return True


def main():
    a=argparse.ArgumentParser(); a.add_argument("--reference",type=Path,required=True); a.add_argument("--root",type=Path,required=True); a.add_argument("--resume",type=Path); args=a.parse_args()
    start=time.monotonic(); root=args.root
    assert shutil.disk_usage(root.parent).free>5*1024**3
    assert not root.exists()
    if args.resume: shutil.copytree(args.resume,root)
    else:
        root.mkdir()
        shutil.copytree(args.reference/"prepared",root/"prepared")
    m=read_json(root/"prepared"/"manifest.json")
    for name,h in m["files"].items():
        if sha256(root/"prepared"/name)!=h: raise ValueError("Frozen file mismatch "+name)
    assert m["model_revision"]=="12040accade4e8a0f71eabdb258fecc2e7e948be"
    assert m["raw_graph_sha256"]=="7d19c6f63f809200a05baf432a66d587cd46d9f91961e2175ffd7dafe7901005"
    data={s:read_jsonl(root/"prepared"/f"{s}.jsonl") for s in ("train","dev")}
    assert len(data["train"])==11186 and len(data["dev"])==1332
    import spacy
    nlp=spacy.load("en_core_web_sm",disable=["ner","lemmatizer","textcat"])
    assert nlp.meta["version"]=="3.8.0"
    rows=parse_rows(data,nlp); selected={s:rerank(r) for s,r in rows.items()}
    man=dict(source=sha256(root/"prepared"/"manifest.json"),parser=nlp.meta["version"],
        package=spacy.__version__,stats={s:dict(rows=len(r),real_edges=sum(len(x["graph_edges"]) for x in r),nonempty=sum(bool(x["graph_nodes"]) for x in r),hash=digest(r)) for s,r in selected.items()})
    assert all(v["real_edges"] and v["nonempty"] for v in man["stats"].values())
    if (root/"retrieval_manifest.json").exists(): assert read_json(root/"retrieval_manifest.json")==man
    write_json(root/"retrieval_manifest.json",man)
    print("VERIFIED FROZEN DATA AND RETRIEVAL",man,flush=True)
    assert torch.cuda.is_available()
    device=torch.device("cuda:0"); tok=AutoTokenizer.from_pretrained(root/"prepared"/"tokenizer",local_files_only=True)
    for key in KEYS:
        if (root/"runs"/key/"dev_metrics.json").exists(): continue
        seed_all(S["seed"]); model=build(key,m,device)
        b=Batch(tok,len(m["fields"]))((selected if SPEC[key]["retrieval"] else rows)["train"][:4],device)
        with torch.autocast("cuda",dtype=torch.float16):
            o=model(b); loss=objective(o,b,model.arm,key)
        assert torch.isfinite(loss); loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if key in ("R5","R6"): assert model.policy[0].weight.grad is not None
        model.eval()
        with torch.no_grad():
            o=model(b,keep=torch.zeros_like(b["graph_present"]))
            assert torch.allclose(o["logits"],o["text_logits"],atol=1e-6)
        del model,b,o,loss;gc.collect();torch.cuda.empty_cache();print("SMOKE PASS",key,flush=True)
    deadline=start+133*60; completed=[]
    for key in KEYS:
        if not run_one(key,root,m,selected if SPEC[key]["retrieval"] else rows,deadline,device): break
        completed.append(key); gc.collect(); torch.cuda.empty_cache()
        write_json(root/"wave_status.json",dict(completed=completed,pending=[k for k in KEYS if k not in completed]))
    write_json(root/"wave_status.json",dict(completed=completed,pending=[k for k in KEYS if k not in completed]))
    report={}
    for key in completed:
        report[key]=read_json(root/"runs"/key/"dev_metrics.json")["metrics"]
    write_json(root/"summary.json",report)
    if len(completed)==len(KEYS):
        groups=np.array([r["group"] for r in data["dev"]]); _,groups=np.unique(groups,return_inverse=True)
        y=np.array([r["label"] for r in data["dev"]]); ids=[(r["id"],r["group"],r["label"]) for r in data["dev"]]
        cms={}
        for k in KEYS:
            folder=root/"runs"/k
            pred=read_jsonl(folder/"predictions.jsonl")
            assert [(r["id"],r["group"],r["label"]) for r in pred]==ids
            cm=np.zeros((groups.max()+1,3,3),dtype=int)
            np.add.at(cm,(groups,y,[r["prediction"] for r in pred]),1);cms[k]=cm
        def f(c): return (2*np.diagonal(c,axis1=-2,axis2=-1)/(c.sum(-1)+c.sum(-2)).clip(1)).mean(-1)
        rng=np.random.default_rng(11); n=len(cms["R6"]); ix=rng.integers(n,size=(2000,n))
        scores={k:f(c[ix].sum(1)) for k,c in cms.items()}
        paired={k:dict(delta=float(f(cms["R6"].sum(0))-f(cms[k].sum(0))),CI95=np.percentile(scores["R6"]-scores[k],[2.5,97.5]).tolist()) for k in cms if k!="R6"}
        write_json(root/"paired.json",paired)
        print("COMPLETE",report,paired,flush=True)
if __name__=="__main__": main()
