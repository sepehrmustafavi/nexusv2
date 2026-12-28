"""Exploratory aspect-conditioned node/edge selection. No dev/test labels enter inference."""
import torch
from torch import nn
from torch.nn import functional as F
from nexus.absa_model import ABSA, masked_softmax
from nexus.model import mean_pool

ARMS = {
 "R0": "text", "R1": "uniform", "R2": "retrieved",
 "R3": "soft", "R4": "imitation", "R5": "rl", "R6": "rl_cf",
}
BUDGET = 4
COST = .02

class EvidenceModel(ABSA):
    def __init__(self, base, arm, cfg, attributes, key):
        super().__init__(base, arm, cfg, attributes)
        self.mode = ARMS[key]
        d = cfg["knowledge_dim"]
        self.token = nn.Linear(base.config.hidden_size, d)
        self.aspect = nn.Linear(d, d, bias=False)
        self.context = nn.Linear(d, d, bias=False)
        self.policy = nn.Sequential(nn.Linear(3*d,d), nn.Tanh(), nn.Linear(d,1))
        self.stop = nn.Linear(2*d,1)
        self.node_key = nn.Linear(d,d,bias=False)
        self.edge_key = nn.Linear(2*d,d)
        self.edge_score = nn.Linear(d,1)
        self.fuse = nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,3))
        self.reliability = nn.Linear(3*d,1)

    def fuse_graph(self, q, tokens, b, x, mask, soft=False, edges=None):
        edges = b["edges"] if edges is None else edges
        valid = edges & mask[:,:,None] & mask[:,None,:]
        n=x.shape[1]
        e = torch.tanh(self.edge_key(torch.cat([x[:,:,None,:].expand(-1,-1,n,-1),
                                               x[:,None,:,:].expand(-1,n,-1,-1)],-1)))
        ew = masked_softmax(self.edge_score(e).squeeze(-1).flatten(1),valid.flatten(1)).reshape_as(valid)
        zedge = (ew[...,None]*e).sum((1,2))
        # Bidirectional interaction before classification: node queries see token context,
        # aspect query attends to contextualized node and edge summaries.
        tokenmask=b["valid"][:,None,:].expand(-1,n,-1)
        a=masked_softmax(x@tokens.transpose(1,2)/x.shape[-1]**.5,tokenmask)
        z=x+self.context(a@tokens)
        score=(self.node_key(z)*q[:,None]).sum(-1)/x.shape[-1]**.5
        w=masked_softmax(score if soft else torch.zeros_like(score),mask)
        zn=(w[...,None]*z).sum(1)
        joint=torch.cat([q,zn,zedge],-1)
        rel=self.reliability(joint).sigmoid()*mask.any(-1,keepdim=True)
        text=self.text_head(q)
        return text+rel*self.fuse(joint), w, rel.squeeze(-1)

    def select(self,q,x,mask,edges,anchors,sample):
        chosen=torch.zeros_like(mask); alive=torch.ones(len(q),dtype=torch.bool,device=q.device)
        lp=q.new_zeros(len(q)); scores=[]; choices=[]
        for _ in range(BUDGET):
            frontier=anchors | (edges & chosen[:,:,None]).any(1)
            eligible=mask & frontier & ~chosen & alive[:,None]
            pooled=(chosen[...,None]*x).sum(1)/chosen.sum(-1,keepdim=True).clamp_min(1)
            h=torch.cat([q,pooled],-1)
            ns=self.policy(torch.cat([x,h[:,None].expand(-1,x.shape[1],-1)],-1)).squeeze(-1)
            logits=torch.cat([ns.masked_fill(~eligible,-1e9), self.stop(h)],-1)
            dist=torch.distributions.Categorical(logits=logits)
            idx=dist.sample() if sample else logits.argmax(-1)
            lp=lp+dist.log_prob(idx)*alive
            pick=F.one_hot(idx,x.shape[1]+1)[:,:-1].bool() & alive[:,None]
            chosen=chosen|pick; alive=alive & (idx<x.shape[1])
            scores.append(logits); choices.append(idx)
        return chosen,lp,scores,choices

    def forward(self,b,keep=None,intervention=None):
        h=self.backbone(input_ids=b["input_ids"],attention_mask=b["attention_mask"]).last_hidden_state.float()
        with torch.autocast(device_type=h.device.type,enabled=False):
            q=self.query(torch.cat([mean_pool(h,b["valid"]),mean_pool(h,b["target"])],-1))
            text=self.text_head(q)
            if self.mode=="text":
                return dict(logits=text,text_logits=text)
            tokens=self.token(h)
            attrs=b["graph_attrs"].float(); avail=b["graph_avail"].float()
            if intervention=="polarity_shuffle": attrs=torch.roll(attrs,1,dims=1); avail=torch.roll(avail,1,dims=1)
            x=torch.tanh(self.nodes(torch.cat([attrs*avail,avail,b["graph_meta"].float()],-1)))
            x=x+self.aspect(q)[:,None]*(b["links"]@tokens)
            mask=b["graph_present"].clone()
            if keep is not None: mask &= keep
            edges=b["edges"] if intervention!="no_edges" else torch.zeros_like(b["edges"])
            anchors=b["links"].sum(-1)>0
            is_hard=self.mode in ("imitation","rl","rl_cf")
            if is_hard:
                chosen,lp,_,_=self.select(q,x,mask,edges,anchors,self.training and self.mode!="imitation")
            else: chosen=mask
            logits,w,rel=self.fuse_graph(q,tokens,b,x,chosen,self.mode in ("soft","imitation","rl","rl_cf"),edges)
            out=dict(logits=logits,text_logits=text,selected=chosen,alpha=w,reliability=rel)
            if self.training:
                y=b["labels"]
                loss=F.cross_entropy(logits,y)+.5*F.cross_entropy(text,y)
                if self.mode=="imitation":
                    # Teacher-forced greedy utility targets, using train labels only.
                    # Singleton utility is computed in one batched pass; STOP competes
                    # with all eligible unused nodes (same frontier and budget as RL).
                    with torch.no_grad():
                        n=x.shape[1]; a=masked_softmax(x@tokens.transpose(1,2)/x.shape[-1]**.5,b["valid"][:,None,:].expand(-1,n,-1))
                        zn=x+self.context(a@tokens)
                        joint=torch.cat([q[:,None].expand_as(zn),zn,torch.zeros_like(zn)],-1)
                        z=text[:,None]+self.reliability(joint).sigmoid()*self.fuse(joint)
                        singleton=F.log_softmax(z,-1).gather(2,y[:,None,None].expand(-1,n,1)).squeeze(-1)
                        base=F.log_softmax(text,-1).gather(1,y[:,None])
                        utility=singleton-base-COST/BUDGET
                    chosen_teacher=torch.zeros_like(mask); alive=torch.ones(len(q),dtype=torch.bool,device=q.device)
                    for _ in range(BUDGET):
                        eligible=mask & (anchors | (edges & chosen_teacher[:,:,None]).any(1)) & ~chosen_teacher & alive[:,None]
                        pool=(chosen_teacher[...,None]*x).sum(1)/chosen_teacher.sum(1,keepdim=True).clamp_min(1)
                        hh=torch.cat([q,pool],-1)
                        ss=self.policy(torch.cat([x,hh[:,None].expand(-1,n,-1)],-1)).squeeze(-1)
                        sl=torch.cat([ss.masked_fill(~eligible,-1e9),self.stop(hh)],-1)
                        target=torch.cat([utility.masked_fill(~eligible,-1e9),torch.zeros_like(base)],-1).argmax(-1)
                        loss=loss+(F.cross_entropy(sl,target,reduction="none")*alive).sum()/alive.sum().clamp_min(1)/BUDGET
                        chosen_teacher=chosen_teacher | (F.one_hot(target,n+1)[:,:-1].bool() & alive[:,None])
                        alive=alive & (target<n)
                if self.mode in ("rl","rl_cf"):
                    with torch.no_grad():
                        greedy,*_=self.select(q,x,mask,edges,anchors,False)
                        gz,_,_=self.fuse_graph(q,tokens,b,x,greedy,True,edges)
                        def utility(z,m):
                            return F.log_softmax(z,-1).gather(1,y[:,None]).squeeze(1)-COST*m.sum(1)/BUDGET
                        advantage=utility(logits,chosen)-utility(gz,greedy)
                    loss=loss-(advantage*lp).mean()
                    out["advantage"]=advantage.detach()
                    if self.mode=="rl_cf":
                        # Only disjoint donor concepts, not assumed sentiment contradictions.
                        donor=b["donor"]; ok=b["negative_valid"]
                        wrong,_,_=self.fuse_graph(q,tokens,b,x[donor],mask[donor],True,edges[donor])
                        divergence=F.kl_div(F.log_softmax(wrong,-1),F.softmax(text.detach(),-1),reduction="none").sum(-1)
                        loss=loss+.25*(divergence*ok).sum()/ok.sum().clamp_min(1)
                out["loss"]=loss
            return out
