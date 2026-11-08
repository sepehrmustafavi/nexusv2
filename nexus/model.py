"""Equations (2)-(15): independent text logits and bounded record contributions."""

import torch
from torch import nn


def adapt(backbone, policy, rank=16, alpha=32, dropout=0.05):
    for p in backbone.parameters():
        p.requires_grad = policy == "full"
    if policy == "flex":
        # Both BERT/RoBERTa and DeBERTa expose encoder.layer. Unfreeze the full
        # embedding module (word/position/type embeddings and embedding LayerNorm).
        if not hasattr(backbone, "embeddings") or not hasattr(backbone, "encoder"):
            raise ValueError("Flexible-TADA requires a supported encoder architecture")
        for module in (backbone.embeddings, backbone.encoder.layer[-1]):
            for p in module.parameters():
                p.requires_grad = True
    elif policy in ("lora", "dora"):
        from peft import LoraConfig, get_peft_model

        typ = backbone.config.model_type
        targets = (
            ["query_proj", "value_proj"] if typ == "deberta-v2" else ["query", "value"]
        )
        names = [name for name, _ in backbone.named_modules()]
        if not all(any(n.endswith("." + t) for n in names) for t in targets):
            raise ValueError(f"Cannot locate attention projections: {typ}")
        backbone = get_peft_model(
            backbone,
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=targets,
                bias="none",
                use_dora=policy == "dora",
            ),
        )
    elif policy not in ("full", "frozen"):
        raise ValueError(policy)
    return backbone


def mean_pool(h, mask):
    return (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class Nexus(nn.Module):
    def __init__(self, backbone, classes, attributes, config):
        super().__init__()
        self.config = config
        self.backbone = adapt(
            backbone,
            config.adaptation,
            config.rank,
            config.alpha,
            config.adapter_dropout,
        )
        hidden = backbone.config.hidden_size
        q, k = config.query_dim, config.knowledge_dim
        # Local RNG keeps text-head initialization matched across all variants.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed + 1000)
            self.null_target = nn.Parameter(torch.randn(hidden) * 0.02)
            self.task_vector = nn.Parameter(torch.randn(16) * 0.02)
            self.query = nn.Sequential(nn.Linear(2 * hidden + 16, q), nn.LayerNorm(q))
            self.text_head = nn.Linear(q, classes)
            self.project = nn.Linear(2 * attributes + 2, k)
            self.rq = nn.Linear(q, k, bias=False)
            self.rs = nn.Linear(hidden, k, bias=False)
            self.rk = nn.Linear(k, k)
            self.relevance = nn.Linear(k, 1, bias=False)
            self.gate = nn.Linear(
                k if config.variant == "context_free" else q + hidden + k, 1
            )
            self.value = nn.Linear(k, classes, bias=False)
            nn.init.zeros_(self.value.weight)
            self.static_head = nn.Linear(k, classes, bias=False)
            nn.init.zeros_(self.static_head.weight)
        # Do not optimize unused branches (and do not count them as trainable).
        if config.variant == "text":
            for name, p in self.named_parameters():
                if not name.startswith(
                    ("backbone.", "query.", "text_head.")
                ) and name not in ("null_target", "task_vector"):
                    p.requires_grad = False
        elif config.variant == "static":
            for module in (
                self.rq,
                self.rs,
                self.rk,
                self.relevance,
                self.gate,
                self.value,
            ):
                module.requires_grad_(False)
        else:
            self.static_head.requires_grad_(False)
            if config.variant == "context_free":
                self.rq.requires_grad_(False)
                self.rs.requires_grad_(False)
            if config.variant == "no_gate":
                self.gate.requires_grad_(False)
            if config.variant == "uniform":
                for module in (self.rq, self.rs, self.rk, self.relevance):
                    module.requires_grad_(False)

        # Remove inactive branches from the deployed object and parameter counts.
        if config.variant == "text":
            inactive = (
                "project",
                "rq",
                "rs",
                "rk",
                "relevance",
                "gate",
                "value",
                "static_head",
            )
        elif config.variant == "static":
            inactive = ("rq", "rs", "rk", "relevance", "gate", "value")
        elif config.variant == "no_gate":
            inactive = ("gate", "static_head")
        elif config.variant == "uniform":
            inactive = ("rq", "rs", "rk", "relevance", "static_head")
        elif config.variant == "context_free":
            inactive = ("rq", "rs", "static_head")
        else:
            inactive = ("static_head",)
        for name in inactive:
            delattr(self, name)

    def encode(self, batch):
        h = self.backbone(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).last_hidden_state
        h = h.float()
        with torch.autocast(device_type=h.device.type, enabled=False):
            return self._query(h, batch)

    def _query(self, h, batch):
        global_h = mean_pool(h, batch["valid"])
        target_h = mean_pool(h, batch["target"])
        has_target = batch["target"].any(1)
        target_h = torch.where(has_target[:, None], target_h, self.null_target[None])
        task = self.task_vector[None].expand(h.shape[0], -1)
        q = self.query(torch.cat([global_h, target_h, task], -1))
        return h, q, self.text_head(q)

    def knowledge(self, state, batch, keep=None):
        h, q, text = state
        present = batch["present"].clone()
        if self.config.variant == "text":
            zero = torch.zeros_like(present, dtype=text.dtype)
            return dict(
                logits=text,
                text_logits=text,
                correction=torch.zeros_like(text),
                contributions=text.new_zeros((*present.shape, text.shape[-1])),
                alpha=zero,
                gates=zero,
                beta=zero,
                eta=zero.sum(1),
                coverage=zero.sum(1),
                present=torch.zeros_like(present),
            )
        if keep is not None:
            present &= keep
        if self.training and self.config.variant != "no_dropout":
            present &= (
                torch.rand(present.shape, device=h.device) >= self.config.record_dropout
            )
            present &= (
                torch.rand((h.shape[0], 1), device=h.device) >= self.config.set_dropout
            )
        spans = batch["spans"].float()
        local = torch.bmm(spans, h) / spans.sum(-1, keepdim=True).clamp_min(1)
        attrs = batch["attributes"].float()
        available = batch["available"].float()
        k = torch.tanh(
            self.project(
                torch.cat([attrs * available, available, batch["metadata"].float()], -1)
            )
        )
        if self.config.variant in ("uniform", "static"):
            e = torch.zeros_like(present, dtype=text.dtype)
        elif self.config.variant == "context_free":
            e = self.relevance(torch.tanh(self.rk(k))).squeeze(-1)
        else:
            e = self.relevance(
                torch.tanh(self.rq(q)[:, None] + self.rs(local) + self.rk(k))
            ).squeeze(-1)
        # Safe empty-set softmax: no NaNs and exactly zero mass/contribution.
        weights = torch.softmax(e.masked_fill(~present, -1e9), -1) * present
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        if self.config.variant in ("no_gate", "static"):
            gates = torch.ones_like(weights)
        else:
            gate_input = (
                k
                if self.config.variant == "context_free"
                else torch.cat([q[:, None].expand(-1, k.shape[1], -1), local, k], -1)
            )
            gates = torch.sigmoid(self.gate(gate_input)).squeeze(-1)
        beta = weights * gates
        if self.config.variant == "static":
            values = self.static_head(k)
        elif self.config.variant == "unbounded":
            values = self.value(k)
        else:
            values = self.config.bound * torch.tanh(self.value(k))
        contributions = beta.unsqueeze(-1) * values
        correction = contributions.sum(1)
        covered = (batch["spans"].bool() & present[:, :, None]).any(1) & batch["valid"]
        return dict(
            logits=text + correction,
            text_logits=text,
            correction=correction,
            contributions=contributions,
            alpha=weights,
            gates=gates,
            beta=beta,
            eta=beta.sum(1),
            coverage=covered.sum(1) / batch["valid"].sum(1).clamp_min(1),
            present=present,
        )

    def forward(self, batch, keep=None, state=None):
        # FP32 new modules make the B*eta bound and trace arithmetic stable in AMP.
        if state is None:
            h, q, text = self.encode(batch)
            state = (h, q, text)
        device = state[0].device.type
        with torch.autocast(device_type=device, enabled=False):
            return self.knowledge(state, batch, keep)

    def new_parameters(self):
        return [
            p
            for name, p in self.named_parameters()
            if p.requires_grad and not name.startswith("backbone.")
        ]

    def trainable_state(self):
        return {
            n: p.detach().cpu().clone()
            for n, p in self.named_parameters()
            if p.requires_grad
        }

    def restore_trainable(self, state):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        if set(state) != names:
            raise ValueError(
                "Trainable checkpoint does not match adaptation/architecture"
            )
        with torch.no_grad():
            for n, p in self.named_parameters():
                if n in state:
                    p.copy_(state[n])
