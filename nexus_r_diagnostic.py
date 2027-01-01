"""Frozen inference-only diagnostic for NEXUS-R, on MAMS dev only. No training or HPO.
Inputs: original GE reference and immutable NEXUS-R version 391147429 output.
Gold candidate oracle is an optimistic finite-window diagnostic, not deployable performance.
Budget changes with a frozen 30%-trained predictor/selector are distribution shifts, not retraining results.
"""
import argparse, time, gc, math
from pathlib import Path
import numpy as np
import nexus_r_pilot as p

SOURCE_SHA = '29c01e9a6189b0e6d449f866b655350ed597ecad7305b0e944b53d7f46a2a5df'

def check(pilot, dev):
    protocol=p.load(pilot/'protocol.json')
    assert protocol['code']==SOURCE_SHA==p.sha(Path(p.__file__))
    assert protocol['manifest']==p.MANIFEST_SHA and protocol['settings']==p.SETTINGS
    status=p.load(pilot/'wave_status.json')
    assert set(status['completed'])==set(p.ARMS) and not status['pending'] and status['split']=='dev'
    assert status['protocol_sha256']==p.sha(pilot/'protocol.json')
    for arm in p.ARMS:
        report=p.previously_complete(pilot,arm,dev); assert report is not None
        if arm!='B2':
            md=pilot/'models'/arm
            assert p.load(md/'protocol.json')['fingerprint']==report['training']['fingerprint']
            assert p.load(md/'finished.json')==report['training']
            for f,h in report['training']['checkpoint_hashes'].items(): assert p.sha(md/f)==h
    return protocol

def load_model(pilot,arm):
    md=pilot/'models'/arm; meta=p.load(md/'finished.json')
    ck=p.T.load(md/'best.pt',map_location='cpu',weights_only=True)
    assert ck['fingerprint']==meta['fingerprint']
    raw=p.make_model(); p.restore(raw,ck['weights']); raw.eval()
    return p.nn.DataParallel(raw) if p.T.cuda.device_count()>1 else raw

def subset(dev,z,mask):
    ix=np.flatnonzero(mask)
    if len(ix)==0: return {'n':0}
    return p.metrics([dev[i] for i in ix],z[ix])

def evaluate(dev,z,groups):
    return {'all':p.metrics(dev,z),'strata':{k:subset(dev,z,v) for k,v in groups.items()}}

def run(ref,pilot,out):
    s=time.monotonic(); p.smoke(); m,_,dev,_=p.validate_reference(ref)
    proto=check(pilot,dev); p.gpu_imports(); assert p.T.cuda.is_available()
    import transformers,peft,sklearn
    rt=proto['runtime']; assert p.T.__version__==rt['torch'] and transformers.__version__==rt['transformers'] and peft.__version__==rt['peft'] and np.__version__==rt['numpy'] and sklearn.__version__==rt['sklearn']
    out.mkdir(parents=True,exist_ok=True)
    groups={}; labels={}
    for r in dev: labels.setdefault(r['group'],set()).add(r['label'])
    links=[]; nodes=[]; edge=[]; lengths=[]
    for r in dev:
        ns=r['graph_nodes']; es=r['graph_edges']; target=set(np.flatnonzero(r['target_mask']))
        asp={i for i,n in enumerate(ns) if target.intersection(n.get('positions',[]))}
        links.append(any((a in asp)!=(b in asp) for a,b in es)); nodes.append(bool(ns)); edge.append(bool(es))
        lengths.append(sum(v and not a for v,a in zip(r['valid'],r['target_mask'])))
    groups.update(has_nodes=np.array(nodes),has_edges=np.array(edge),aspect_link=np.array(links),no_aspect_link=~np.array(links),mixed=np.array([len(labels[r['group']])>1 for r in dev]),long=np.array(lengths)>=np.median(lengths))
    result={'protocol':{'pilot_protocol_sha256':p.sha(pilot/'protocol.json'),'reference_manifest_sha256':p.MANIFEST_SHA,'source_sha256':SOURCE_SHA,'split':'dev','n':len(dev),'seed':11,'training':False},'coverage':{k:int(v.sum()) for k,v in groups.items()},'ratios':{},'note':'Single-seed, reused dev; fixed trained model; gold oracle only within generated windows; different evidence lengths may be OOD.'}
    sel=p.load(pilot/'selectors/R2.json'); assert sel['graph']=='R2'; w=np.array(sel['weights']); scale=np.array(sel['scale']); nf=len(m['fields'])
    yt=np.array([r['label'] for r in dev]); ix=np.arange(len(dev))
    models={a:load_model(pilot,a) for a in ('B0','R2')}
    original={a:p.rows(pilot/'reports'/a/'predictions.jsonl') for a in models}
    def replay(arm,z):
        old=np.array([r['logits'] for r in original[arm]]); new=z.argmax(1); same=float(np.mean(new==old.argmax(1)))
        delta=float(np.max(np.abs(z-old))); print('REPLAY',arm,same,delta,flush=True)
        assert same>=.999 and delta<.03, 'Frozen replay mismatch'
        return {'prediction_agreement':same,'max_logit_error':delta}
    full={a:p.logits(model,dev) for a,model in models.items()}
    result['replay']={'B0':replay('B0',full['B0'])}
    # Candidate scores do not use labels, except oracle explicitly below.
    for ratio in (.30,.50,.70,1.0):
        p.RATIO=ratio
        cs,real=p.select_features(dev,'R2',nf); _,zero=p.select_features(dev,'R1',nf); _,wrong=p.select_features(dev,'R3',nf)
        choice={k:p.pick(v,w,scale) for k,v in [('real',real),('zero',zero),('wrong',wrong)]}
        choice['random_window']=[int(np.random.default_rng(int(p.digest([11,r['id'],ratio])[:12],16)).integers(len(c))) for r,c in zip(dev,cs)]
        cuts=np.cumsum([0]+[len(c) for c in cs]); flat=[p.view(r,c) for r,cc in zip(dev,cs) for c in cc]
        block={'n_windows':len(flat),'mean_retained_nonaspect':float(np.mean([len(c[0])/max(1,l) for c,l in zip(cs,lengths)])), 'graph_varies_across_candidates':int(sum(np.any(np.ptp(x[:,p.HASH_DIM+5:],axis=0)>1e-8) for x in real)), 'changed_vs_real':{k:int(sum(a!=b for a,b in zip(choice['real'],v))) for k,v in choice.items()},'models':{}}
        for arm,model in models.items():
            allz=p.logits(model,flat); pp=p.probs(allz); picks={k:np.array([cuts[i]+j for i,j in enumerate(v)]) for k,v in choice.items()}
            # Teacher-based oracle is label-free: maximize full teacher predicted-class retention, for each predictor separately.
            yhat=full[arm].argmax(1)
            picks['retention_oracle'] = np.array([cuts[i]+int(np.argmax(pp[cuts[i]:cuts[i+1],yhat[i]])) for i in ix])
            picks['gold_oracle'] = np.array([cuts[i]+int(np.argmax(pp[cuts[i]:cuts[i+1],yt[i]])) for i in ix])
            # Exact candidate accuracy ceiling: existence of a correctly classified candidate, not gold probability ranking.
            oracle_correct=np.array([np.any(allz[cuts[i]:cuts[i+1]].argmax(1)==yt[i]) for i in ix])
            evals={k:evaluate(dev,allz[v],groups) for k,v in picks.items()}
            evals['full_text']=evaluate(dev,full[arm],groups)
            evals['candidate_accuracy_ceiling']=float(oracle_correct.mean())
            evals['real_vs_zero_correctness']={'help':int(np.sum((allz[picks['real']].argmax(1)==yt)&(allz[picks['zero']].argmax(1)!=yt))), 'hurt':int(np.sum((allz[picks['real']].argmax(1)!=yt)&(allz[picks['zero']].argmax(1)==yt)))}
            if arm=='R2':
                if ratio==.30:
                    result['replay']['R2']=replay('R2',p.logits(model,[p.view(r,c[j]) for r,c,j in zip(dev,cs,choice['real'])])); traces=p.rows(pilot/'reports/R2/rationales.jsonl'); assert [r['id'] for r in traces]==[r['id'] for r in dev]; assert all(list(c[j])==t['selected_positions'] for c,j,t in zip(cs,choice['real'],traces))
                chosen=[c[j] for c,j in zip(cs,choice['real'])]; z=allz[picks['real']]; keep=p.probs(z); y=z.argmax(1); baseline=p.probs(full[arm]); drop=p.probs(p.logits(model,[p.view(r,c,True) for r,c in zip(dev,chosen)])); rnd=p.probs(allz[picks['random_window']]); evals['faithfulness']={'sufficiency':float(np.mean(baseline[ix,y]-keep[ix,y])),'comprehensiveness':float(np.mean(baseline[ix,y]-drop[ix,y])),'matched_random_window_gap':float(np.mean(keep[ix,y]-rnd[ix,y])),'prediction_agreement_full':float(np.mean(y==full[arm].argmax(1)))}
            block['models'][arm]=evals
        result['ratios'][str(ratio)]=block; p.write(out/'diagnostic.json',result)
        print('BUDGET',ratio,'R2', {k:v['all']['macro_f1'] for k,v in block['models']['R2'].items() if isinstance(v,dict) and 'all' in v},'changed',block['changed_vs_real'],flush=True)
    p.RATIO=.30
    result['elapsed_seconds']=time.monotonic()-s; p.write(out/'diagnostic.json',result); p.write(out/'wave_status.json',{'complete':True,'ratios':[.3,.5,.7,1.0],'split':'dev','training':False,'report_sha256':p.sha(out/'diagnostic.json')}); print('DIAGNOSTIC COMPLETE: NO TRAINING',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--reference',type=Path,required=True); a.add_argument('--pilot',type=Path,required=True); a.add_argument('--output',type=Path,required=True); args=a.parse_args(); run(args.reference,args.pilot,args.output)
