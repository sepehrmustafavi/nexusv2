"""Faithfulness-guided policy for the recovered legacy scalar-fusion proxy."""
import torch
from torch import nn
from torch.nn import functional as F
from types import SimpleNamespace
from nexus.legacy_gate import LegacyGate

ARMS={
 "F0":dict(kind="text"),"F1":dict(kind="mean"),"F2":dict(kind="cross"),
 "F3":dict(kind="policy",utility=1.,comp=0.,suff=0.,infid=0.),
 "F4":dict(kind="policy",utility=0.,comp=.4,suff=.5,infid=.2),
 "F5":dict(kind="policy",utility=1.,comp=.4,suff=.5,infid=.2),
 "F6":dict(kind="policy",utility=1.,comp=.4,suff=0.,infid=.2),
 "F7":dict(kind="policy",utility=1.,comp=.4,suff=.5,infid=0.),
}
# All policy arms share warmup, entropy, sparsity, architecture and supervised objective.
POLICY=dict(warmup_epochs=1,entropy=.015,cost=.025,teacher=.3,policy_weight=1.,utility_teacher_threshold=.005)

def class_prob(z,k):
    return z.softmax(-1).gather(1,k[:,None]).squeeze(1)

def class_logp(z,k):
    return z.log_softmax(-1).gather(1,k[:,None]).squeeze(1)

def additive(text, raw, selected):
    c=raw*selected[...,None]/selected.sum(-1,keepdim=True).clamp_min(1)[...,None]
    return text+c.sum(1),c

def faithfulness(text,raw,allmask,chosen,k,removed):
    dense,_=additive(text,raw,allmask)
    selected,attr=additive(text,raw,chosen)
    complement,_=additive(text,raw,allmask & ~chosen)
    perturb,_=additive(text,raw,chosen & ~removed)
    comp=class_prob(dense,k)-class_prob(complement,k)
    suff=(class_prob(dense,k)-class_prob(selected,k)).abs()
    predicted=(attr*removed[...,None]).sum(1).gather(1,k[:,None]).squeeze(1)
    actual=(selected-perturb).gather(1,k[:,None]).squeeze(1)
    return comp,suff,(predicted-actual).square()

class FaithfulLegacy(LegacyGate):
    def __init__(self,base,fields,cfg,key):
        self.spec=ARMS[key]
        kind=self.spec["kind"]
        config=SimpleNamespace(variant={"text":"legacy_text","mean":"legacy_mean","cross":"legacy_cross_attention","policy":"legacy_cross_attention"}[kind],adaptation="lora",**{k:cfg[k] for k in ("seed","rank","alpha","adapter_dropout","knowledge_dim")})
        super().__init__(base,3,fields,config)
        self.mode=kind
        self.epoch=0
        if kind=="policy":
            h=base.config.hidden_size
            self.policy=nn.Sequential(nn.Linear(2*h+3,cfg["knowledge_dim"]),nn.Tanh(),nn.Linear(cfg["knowledge_dim"],1))
            nn.init.zeros_(self.policy[-1].bias)

    def forward(self,b,keep=None,intervention=None,force_mask=None):
        tokens,cls,text=self.encode(b)
        with torch.autocast(device_type=text.device.type,enabled=False):
            # Real aspect-ranked graph nodes; polarity-bearing nodes only.
            present=b["graph_present"] & b["graph_avail"][...,self.polarity].bool()
            if self.mode=="text":
                return dict(logits=text,text_logits=text,loss=F.cross_entropy(text,b["labels"]) if self.training else None)
            pol=b["graph_attrs"][...,self.polarity:self.polarity+1].float()
            if intervention=="polarity_shuffle": pol=torch.roll(pol,1,1)
            spans=b["links"].bool()
            local=b["links"]@tokens
            g=self.gate(cls,local,pol,tokens,spans,present,b["valid"]) if self.mode in ("cross","policy") else torch.ones_like(present,dtype=text.dtype)
            raw=g[...,None]*self.polarity_head(pol)
            if self.mode=="policy":
                # Degree is observed from the actual semantic links, not synthetic token edges.
                deg=(b["edges"] & present[:,:,None] & present[:,None,:]).sum(-1,keepdim=True).float().log1p()
                features=torch.cat([cls[:,None].expand_as(local),local,pol,g[...,None].detach(),deg],-1)
                policy_logits=self.policy(features).squeeze(-1)
                dist=torch.distributions.Bernoulli(logits=policy_logits)
                greedy=(policy_logits>=0)&present
                chosen=(dist.sample().bool()&present) if self.training and self.epoch>=POLICY["warmup_epochs"] else greedy
                if self.training and self.epoch<POLICY["warmup_epochs"]: chosen=present
            else:
                chosen=present
            if force_mask is not None: chosen=force_mask & present
            if keep is not None: chosen=chosen&keep
            z,c=additive(text,raw,chosen)
            dense,_=additive(text,raw,present)
            out=dict(logits=z,text_logits=text,selected=chosen,alpha=c.abs().sum(-1),contributions=c,
                     reliability=g.mul(chosen).sum(1)/chosen.sum(1).clamp_min(1),
                     raw=raw,candidates=present,dense_logits=dense)
            if self.training:
                y=b["labels"]
                loss=F.cross_entropy(z,y)
                if self.mode=="policy":
                    # Shared dense warmup and an independent text objective.
                    loss=loss+.25*F.cross_entropy(text,y)+.25*F.cross_entropy(dense,y)
                    with torch.no_grad():
                        singleton=text[:,None]+raw
                        gain=singleton.log_softmax(-1).gather(2,y[:,None,None].expand(-1,raw.shape[1],1)).squeeze(-1)-class_logp(text,y)[:,None]
                        teacher=(gain>POLICY["utility_teacher_threshold"]).float()
                    if self.epoch<POLICY["warmup_epochs"]:
                        imitation=F.binary_cross_entropy_with_logits(policy_logits,teacher,reduction="none")
                        loss=loss+POLICY["teacher"]*(imitation*present).sum()/present.sum().clamp_min(1)
                    else:
                        with torch.no_grad():
                            rnd=torch.rand_like(policy_logits)<.5
                            k=dense.argmax(-1) # anchor reference class; not ground truth explanation
                            def reward(m):
                                pred,_=additive(text,raw,m)
                                comp,suff,infid=faithfulness(text,raw,present,m,k,m&rnd)
                                u=class_logp(pred,y)-class_logp(text,y)
                                cost=m.sum(-1)/present.sum(-1).clamp_min(1)
                                return self.spec["utility"]*u+self.spec["comp"]*comp-self.spec["suff"]*suff-self.spec["infid"]*infid-POLICY["cost"]*cost
                            advantage=(reward(chosen)-reward(greedy)).clamp(-5,5)
                        lp=(dist.log_prob(chosen.float())*present).sum(-1)/present.sum(-1).clamp_min(1)
                        ent=(dist.entropy()*present).sum(-1)/present.sum(-1).clamp_min(1)
                        loss=loss-POLICY["policy_weight"]*(advantage*lp).mean()-POLICY["entropy"]*ent.mean()
                        out["advantage"]=advantage
                out["loss"]=loss
            return out
