"""Frozen FRL dev-only counterfactual audit; never trains or reads test examples."""
import copy, json, hashlib, sys, time
from pathlib import Path
import numpy as np
import torch
import spacy
from transformers import AutoTokenizer
from frl_run import Batch, build, parse_rows, rerank, S, P, SPEC, EXT_SHA
from nexus.util import read_json, read_jsonl, sha256, digest, source_hash, write_json, write_jsonl, seed_all, environment
from frl_model import POLICY

def require(x,msg):
    if not x: raise RuntimeError(msg)

def donors(rows):
    # Deterministic, different sentence, disjoint concepts, nearest node count. No labels.
    sets=[{n['concept'] for n in r['graph_nodes']} for r in rows]
    out=[]
    for i,r in enumerate(rows):
        eligible=[j for j,s in enumerate(rows) if s['group']!=r['group'] and sets[j] and sets[i] and not sets[i]&sets[j]]
        out.append(min(eligible,key=lambda j:(abs(len(sets[j])-len(sets[i])),j)) if eligible else i)
    return out

def unground(row, donor):
    r=copy.deepcopy(row)
    r['graph_nodes']=copy.deepcopy(donor['graph_nodes'])
    for node in r['graph_nodes']: node['positions']=[]
    r['graph_edges']=copy.deepcopy(donor['graph_edges'])
    return r

@torch.inference_mode()
def run():
    roots=[p.parent for p in Path('/kaggle/input').rglob('retrieval_manifest.json') if p.parent.name=='nexus-frl']
    require(len(roots)==1,'Expected single FRL reference')
    root=roots[0]; out=Path('/kaggle/working/nexus-frl-interventions'); out.mkdir()
    require(read_json(root/'wave_status.json')['completed']==list(SPEC),'Incomplete FRL source')
    m=read_json(root/'prepared/manifest.json')
    require(m['model_revision']=='12040accade4e8a0f71eabdb258fecc2e7e948be','Wrong backbone')
    require(sha256(root/'prepared/dev.jsonl')==m['files']['dev.jsonl'],'Dev hash mismatch')
    orig=read_jsonl(root/'prepared/dev.jsonl'); require(len(orig)==1332,'Wrong dev size')
    nlp=spacy.load('en_core_web_sm',disable=['ner','lemmatizer','textcat'])
    rows=rerank(parse_rows({'dev':orig},nlp)['dev'])
    rm=read_json(root/'retrieval_manifest.json')
    require(nlp.meta['version']==rm['parser'] and spacy.__version__==rm['package'] and digest(rows)==rm['stats']['dev']['hash'],'Retrieval identity mismatch')
    require(torch.cuda.is_available(),'GPU unavailable')
    device=torch.device('cuda:0'); tok=AutoTokenizer.from_pretrained(root/'prepared/tokenizer',local_files_only=True)
    collate=Batch(tok,len(m['fields'])); d=donors(rows); eligible=np.array([i!=j for i,j in enumerate(d)])
    true_un=[unground(r,r) for r in rows]; wrong_un=[unground(r,rows[j]) for r,j in zip(rows,d)]
    ids=[(r['id'],r['group'],r['label']) for r in rows]
    y=np.array([r['label'] for r in rows]); groups=np.array([r['group'] for r in rows])
    summary={}
    start=time.monotonic()
    for key in ('F4','F5'):
        folder=root/'runs'/key; p=read_json(folder/'protocol.json'); dm=read_json(folder/'dev_metrics.json')
        fp=p.pop('fingerprint')
        require(digest(p)==fp==dm['fingerprint'],'Protocol fingerprint mismatch')
        require(p['extension']==EXT_SHA and p['model_code']==sha256(Path(__file__).with_name('frl_model.py')) and p['source']==source_hash(),'Source mismatch')
        require(p['manifest']==sha256(root/'prepared/manifest.json') and p['dependency_manifest']==sha256(root/'retrieval_manifest.json'),'Manifest mismatch')
        require(p['settings']==S and p['policy']==POLICY and p['arm']==SPEC[key],'Settings mismatch')
        require(p['gpu']==torch.cuda.get_device_name(device) and p['packages']==environment()['packages'],'Environment mismatch')
        require(sha256(folder/'best.pt')==dm['checkpoint_hashes']['best.pt'],'Checkpoint mismatch')
        require(sha256(folder/'predictions.jsonl')==dm['predictions_sha256'],'Prediction checksum mismatch')
        prior=read_jsonl(folder/'predictions.jsonl'); require([(r['id'],r['group'],r['label']) for r in prior]==ids,'Prediction order mismatch')
        seed_all(S['seed']); model=build(key,m,device); ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
        require(ck['fingerprint']==fp,'Checkpoint identity mismatch')
        model.restore_trainable(ck['model']); model.eval()
        variants={k:[] for k in ('full','empty','polarity_zero_fixed','polarity_flip_fixed','polarity_flip_reselect','true_ungrounded','wrong_ungrounded')}
        active=[]
        for i in range(0,len(rows),S['batch']):
            require(time.monotonic()-start<70*60,'Operational audit deadline')
            rr=rows[i:i+S['batch']]; b=collate(rr,device)
            with torch.autocast('cuda',dtype=torch.float16):
                o=model(b); active.extend(o['selected'].any(-1).cpu().tolist())
                variants['full'].extend(o['logits'].cpu().tolist()); variants['empty'].extend(o['text_logits'].cpu().tolist())
                for name,scale,fixed in [('polarity_zero_fixed',0,True),('polarity_flip_fixed',-1,True),('polarity_flip_reselect',-1,False)]:
                    bb=dict(b); bb['graph_attrs']=b['graph_attrs'].clone(); bb['graph_attrs'][...,model.polarity]*=scale
                    z=model(bb,force_mask=o['selected'] if fixed else None)['logits']; variants[name].extend(z.cpu().tolist())
                for name,src in [('true_ungrounded',true_un),('wrong_ungrounded',wrong_un)]:
                    z=model(collate(src[i:i+S['batch']],device))['logits']; variants[name].extend(z.cpu().tolist())
        require(np.array_equal(np.argmax(variants['full'],axis=1),[r['prediction'] for r in prior]),'Saved full predictions failed exact replay')
        require(np.allclose(variants['full'],prior_logits:=[r['logits'] for r in prior],rtol=0.005,atol=0.005),'Saved full logits mismatch')
        require(np.allclose(variants['empty'],variants['polarity_zero_fixed'],atol=1e-6),'Zero polarity not empty')
        z={k:np.array(v) for k,v in variants.items()}; preds={k:v.argmax(1) for k,v in z.items()}
        active=np.array(active); stats={}
        for name,v in z.items():
            ref='true_ungrounded' if name=='wrong_ungrounded' else 'full'
            mask=eligible if name=='wrong_ungrounded' else np.ones(len(rows),bool)
            delta=(preds[name]==y).astype(int)-(preds[ref]==y).astype(int)
            group=np.unique(groups[mask]); sums=np.array([delta[mask&(groups==g)].sum() for g in group]); counts=np.array([(mask&(groups==g)).sum() for g in group]); rng=np.random.default_rng(11); ix=rng.integers(len(group),size=(2000,len(group)))
            stats[name]={'metrics':P.metrics(rows,v)[0], 'reference':ref,'paired_n':int(mask.sum()),'accuracy_delta':float(delta[mask].mean()),'cluster_bootstrap_ci95':np.percentile(sums[ix].sum(1)/counts[ix].sum(1),[2.5,97.5]).tolist(),'prediction_change_rate':float(np.mean(preds[name][mask]!=preds[ref][mask])), 'active_n':int((mask&active).sum()),'active_change_rate':float(np.mean(preds[name][mask&active]!=preds[ref][mask&active])) if (mask&active).any() else None}
        write_jsonl(out/(key+'_predictions.jsonl'),[dict(id=r['id'], group=r['group'], label=r['label'], donor_id=rows[d[i]]['id'], donor_eligible=bool(eligible[i]), active=bool(active[i]), logits={k:v[i].tolist() for k,v in z.items()}) for i,r in enumerate(rows)])
        summary[key]={'fingerprint':fp,'stats':stats,'checkpoint_sha256':dm['checkpoint_hashes']['best.pt']}
        write_json(out/'report.json',dict(scope='dev only; frozen single seed; wrong graph ungrounded matched control, not contradictory',arms=summary,complete=False))
        print(key,json.dumps(stats),flush=True)
        del model,ck; torch.cuda.empty_cache()
    write_json(out/'report.json',dict(scope='dev only; frozen single seed; wrong graph ungrounded matched control, not contradictory',arms=summary,complete=True))
    print('INTERVENTIONS COMPLETE',flush=True)
if __name__=='__main__': run()
