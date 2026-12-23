"""FedP^2EFT (Lee et al., AAAI 2026) on top of a federated base adapter, for fed_massive_parse.py --fedp2eft.

Follows the authors' code (github.com/SamsungLabs/fedp2eft, src/apps/clients/fedp2eft_sft_client.py,
src/models/btlora/layer.py, src/models/weight_net.py, src/models/model_utils.py):

  base       the frozen federated model: the base LM with the final global adapter of a FedIT run (adapters.pt), or
             with each language's own adapter of a DALS run (adapters_<locale>.pt), applied to that language's clients
  BT-LoRA    a fresh personal LoRA on the same modules, base(x) + (alpha / r) B (lambda * (A x)), with one scale
             lambda_i per rank (r = r_init ranks per module, alpha = 2 r_init)
  features   per nn.Linear of the base model (all of them, lm_head included), the mean and standard deviation of its
             input over the tokens of the client's training prompts (BT-LoRA off)
  PSG        Linear(F, 2F) - PReLU - Linear(2F, modules x r_init), Xavier-normal weights with gain 1e-6, biases 1e-4,
             output clamped to [1e-4, 1000] with a straight-through gradient
  training   each round the server samples clients; a client sets lambda to the PSG's output, trains (A, B, lambda) of a
             freshly initialised BT-LoRA (Stage 1: task loss + alpha_s / N sum |B_:,i|_1 / lambda_i
             + alpha_p / N sum (100 lambda_i + log lambda_i); AdamW, task rate for A and B, 1e-2 for lambda, constant),
             then fits the PSG to the trained lambda (Stage 2: L1, Adam 1e-4); the server averages the PSGs by data size
  deployment every client keeps the top budget x modules entries of the PSG's lambda (all modules together), freezes
             lambda, and trains A and B of the kept ranks for --p2-epochs epochs on its data (linear decay, as the
             Hugging Face trainer the authors use); --fedp2eft lora instead keeps the first budget ranks of every module
             at lambda = 1 (plain rank-budget LoRA personalization, the paper's LoRA baseline)

Every client is evaluated on its language's dev and test sets with its own personalized model; a language's score is
the mean over its clients.  Where the paper does not fix a value for this scale (Stage-1 steps, rounds, clients per
round), the federated schedule of the base run is reused: rounds and clients per round as FedIT, Stage 1 = FedIT's
local steps.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ClampSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lo, hi):
        return torch.clamp(x, min=lo, max=hi)

    @staticmethod
    def backward(ctx, g):
        return g, None, None


def clamp_ste(x: torch.Tensor) -> torch.Tensor:
    return ClampSTE.apply(x, 1e-4, 1000.0)


class BTLoRALinear(nn.Module):
    """Personal BayesTune-LoRA on top of a frozen module (here the base run's LoRALinear)."""

    def __init__(self, inner: nn.Module, in_features: int, out_features: int, r: int, alpha: float, device):
        super().__init__()
        self.inner = inner
        self.r = r
        self.scale = alpha / r
        self.a = nn.Parameter(torch.zeros(r, in_features, device=device))
        self.b = nn.Parameter(torch.zeros(out_features, r, device=device))
        self.lam = None  # (modules, r) tensor or Parameter shared by all modules, or None (personal adapter off)
        self.row = 0  # this module's row of lam

    def reset(self, gen: torch.Generator) -> None:
        with torch.no_grad():
            a = torch.empty(self.a.shape)
            bound = 1.0 / math.sqrt(self.a.shape[1])  # kaiming_uniform_(a=sqrt(5)), as nn.Linear / PEFT's lora_A
            a.uniform_(-bound, bound, generator=gen)
            self.a.copy_(a.to(self.a.device))
            self.b.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        if self.lam is None:
            return out
        lam = clamp_ste(self.lam[self.row])  # indexed and clamped in every forward, so each backward has its own graph
        return out + self.scale * F.linear(F.linear(x, self.a) * lam.to(x.dtype), self.b)


class PSG(nn.Module):
    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.first = nn.Sequential(nn.Linear(n_in, 2 * n_in), nn.PReLU())
        self.last = nn.Linear(2 * n_in, n_out)
        for m in (self.first[0], self.last):
            nn.init.xavier_normal_(m.weight, 1e-6)
            m.bias.data.fill_(1e-4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return clamp_ste(self.last(self.first(x)))


def run_fedp2eft(out, args, model, tok, mods, lora, clients, client_locales, encoded, dev, test, log, device, started,
                 locales, evaluate, collate) -> None:
    n_mod = len(lora)
    r0 = args.p2_rinit
    keep_k = args.p2_budget * n_mod
    for m in lora:
        for p in (m.lora_a, m.lora_b):
            p.requires_grad_(False)

    # Base adapters: one global (FedIT) or one per language (DALS: shared adapter plus the language's residual).
    from pathlib import Path
    src = Path(args.load_adapters)
    base_of = {}
    if src.is_dir():
        for l in locales:
            base_of[l] = torch.load(src / f"adapters_{l}.pt", map_location="cpu")
    else:
        g = torch.load(src, map_location="cpu")
        base_of = {l: g for l in locales}

    def set_base(l: str) -> None:
        with torch.no_grad():
            for (index, name, _), m in zip(mods, lora):
                e = base_of[l][f"{index}.{name}"]
                assert abs(e["scale"] - m.scale) < 1e-9
                m.lora_a.copy_(e["a"].to(device))
                m.lora_b.copy_(e["b"].to(device))

    bt = []
    for (index, name, _), m in zip(mods, lora):
        w = BTLoRALinear(m, m.base.in_features, m.base.out_features, r0, 2.0 * r0, device)
        setattr(model.model.layers[index].self_attn, name, w)
        bt.append(w)
    bt_params = [p for w in bt for p in (w.a, w.b)]

    def set_lam(lam) -> None:  # lam: (n_mod, r0) tensor / Parameter, or None
        for i, w in enumerate(bt):  # through __dict__: a Parameter must not become a parameter of the module
            w.__dict__["lam"] = lam
            w.row = i

    # --- client meta-data: input mean / sd of every nn.Linear of the base model over the client's training prompts
    linears = [m for name, m in model.named_modules() if isinstance(m, nn.Linear)]
    stats = None
    mask_box = {}

    def hook(k):
        def fn(mod, inp, outp):
            x = inp[0].double()
            msk = mask_box["m"].unsqueeze(-1).to(x.dtype)  # (B, T, 1): real prompt tokens only
            stats[k] += torch.stack([(x * msk).sum(), (x.pow(2) * msk).sum(), msk.sum() * x.shape[-1]])
        return fn

    @torch.no_grad()
    def features(c: int) -> torch.Tensor:
        nonlocal stats
        stats = [torch.zeros(3, dtype=torch.float64, device=device) for _ in linears]
        hs = [lin.register_forward_hook(hook(k)) for k, lin in enumerate(linears)]
        was = model.training
        model.eval()
        set_lam(None)
        rows = [encoded[i] for i in clients[c]]
        prompts = [(ids[: sum(1 for t in lab if t == -100)], []) for ids, lab in rows]
        for m0 in range(0, len(prompts), 64):
            batch = collate(prompts[m0 : m0 + 64], tok.pad_token_id, device)
            mask_box["m"] = batch["attention_mask"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        for h in hs:
            h.remove()
        model.train(was)
        f = []
        for s, ss, n in (t.tolist() for t in stats):
            mean = s / n
            var = max(ss / n - mean * mean, 0.0) * n / max(n - 1, 1)
            f += [mean, math.sqrt(var + 1e-5)]
        return torch.tensor(f, dtype=torch.float32, device=device)

    def step_loss(idx: list[int]) -> torch.Tensor:
        n_tok = sum(sum(1 for t in encoded[i][1] if t != -100) for i in idx)
        total = 0.0
        for m0 in range(0, len(idx), args.micro_batch):
            batch = collate([encoded[i] for i in idx[m0 : m0 + args.micro_batch]], tok.pad_token_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            shift = logits[:, :-1].float()
            loss = F.cross_entropy(shift.reshape(-1, shift.shape[-1]), batch["labels"][:, 1:].reshape(-1),
                                   ignore_index=-100, reduction="sum") / n_tok
            loss.backward()
            total += float(loss.detach())
        return total

    feats = {}
    t0 = time.time()
    for c in range(len(clients)):
        set_base(client_locales[c])
        feats[c] = features(c)
    log.write(json.dumps({"p2_event": "features", "dim": int(feats[0].numel()), "seconds": time.time() - t0}) + "\n")
    log.flush()

    psg = PSG(feats[0].numel(), n_mod * r0).to(device)
    rng = np.random.default_rng(args.seed + 7919)
    gen = torch.Generator().manual_seed(args.seed + 104729)
    stage1_steps = 0
    model.train()

    # --- federated training of the PSG (FedP2EFT only; the LoRA baseline has no PSG)
    if args.fedp2eft == "fedp2eft":
        sample = args.p2_sample or args.sample
        for rnd in range(1, args.p2_rounds + 1):
            chosen = rng.choice(len(clients), size=min(sample, len(clients)), replace=False)
            glob = {k: v.detach().clone() for k, v in psg.state_dict().items()}
            acc = {k: torch.zeros_like(v) for k, v in glob.items()}
            wsum, s1_losses, l1_losses, lam_means = 0.0, [], [], []
            for c in chosen:
                c = int(c)
                set_base(client_locales[c])
                psg.load_state_dict(glob)
                with torch.no_grad():
                    lam0 = psg(feats[c]).view(n_mod, r0)
                lam = nn.Parameter(lam0.clone())
                for w in bt:
                    w.reset(gen)
                set_lam(lam)
                opt = torch.optim.AdamW([{"params": bt_params, "lr": args.p2_lr}, {"params": [lam], "lr": args.p2_bt_lr}],
                                        weight_decay=0.0)
                n_c = float(len(clients[c]))
                for _ in range(args.p2_stage1_steps):
                    idx = rng.choice(clients[c], size=args.batch_size, replace=False).tolist()
                    opt.zero_grad(set_to_none=True)
                    ce = step_loss(idx)  # task loss, backward into A, B and lam
                    lam_c = clamp_ste(lam)
                    sig = sum((w.b.abs().sum(0) / lam_c[i]).sum() for i, w in enumerate(bt))
                    spa = (100.0 * lam_c + torch.log(lam_c)).sum()
                    (args.p2_alpha_s / n_c * sig + args.p2_alpha_p / n_c * spa).backward()
                    torch.nn.utils.clip_grad_norm_(bt_params, 1.0)  # as the authors' trainer: lambda is not clipped
                    opt.step()
                    s1_losses.append(ce)
                stage1_steps += args.p2_stage1_steps
                target = clamp_ste(lam.detach()).flatten()
                popt = torch.optim.Adam(psg.parameters(), lr=1e-4)
                for _ in range(args.p2_stage2_steps):
                    popt.zero_grad(set_to_none=True)
                    l1 = (psg(feats[c]) - target).abs().sum()
                    l1.backward()
                    popt.step()
                l1_losses.append(float(l1.detach()))
                lam_means.append(float(target.mean()))
                for k, v in psg.state_dict().items():
                    acc[k] += n_c * v.detach()
                wsum += n_c
            set_lam(None)
            psg.load_state_dict({k: v / wsum for k, v in acc.items()})
            log.write(json.dumps({"p2_round": rnd, "stage1_loss": float(np.mean(s1_losses)),
                                  "l1": float(np.mean(l1_losses)), "lam_mean": float(np.mean(lam_means))}) + "\n")
            log.flush()

    # --- deployment: every client personalizes its own adapter from the base and is evaluated on its language
    per_client, chosen_ranks, pers_steps = {}, {}, 0
    frames_dev = {l: g.reset_index(drop=True) for l, g in dev.groupby("locale")}
    frames_test = {l: g.reset_index(drop=True) for l, g in test.groupby("locale")}
    base_eval = {}
    for l in locales:
        set_base(l)
        set_lam(None)
        base_eval[l] = {"dev": evaluate(model, tok, frames_dev[l], args.eval_batch, args.max_new_tokens, keep_records=False),
                        "test": evaluate(model, tok, frames_test[l], args.eval_batch, args.max_new_tokens,
                                         keep_records=True)}
    for c in range(len(clients)):
        l = client_locales[c]
        set_base(l)
        with torch.no_grad():
            if args.fedp2eft == "fedp2eft":
                lam_full = psg(feats[c]).flatten()
                top = torch.topk(lam_full, keep_k, sorted=False).indices
                lam = torch.zeros_like(lam_full)
                lam[top] = lam_full[top]
                lam = lam.view(n_mod, r0)
            else:
                lam = torch.zeros(n_mod, r0, device=device)
                lam[:, : args.p2_budget] = 1.0
        chosen_ranks[c] = (lam > 0).sum(1).tolist()
        for w in bt:
            w.reset(gen)
        set_lam(lam)
        opt = torch.optim.AdamW(bt_params, lr=args.p2_lr, weight_decay=0.0)
        order_rng = np.random.default_rng(args.seed * 1000 + c)
        per_epoch = math.ceil(len(clients[c]) / args.batch_size)
        total = int(round(args.p2_epochs * per_epoch))
        schedule = []
        while len(schedule) < total:
            perm = order_rng.permutation(clients[c]).tolist()
            schedule += [perm[k : k + args.batch_size] for k in range(0, len(perm), args.batch_size)]
        schedule = schedule[:total]
        model.train()
        losses = []
        for s, idx in enumerate(schedule):
            for gparam in opt.param_groups:
                gparam["lr"] = args.p2_lr * (1.0 - s / max(1, total))
            opt.zero_grad(set_to_none=True)
            losses.append(step_loss(idx))
            torch.nn.utils.clip_grad_norm_(bt_params, 1.0)
            opt.step()
        pers_steps += total
        per_client[c] = {"dev": evaluate(model, tok, frames_dev[l], args.eval_batch, args.max_new_tokens, keep_records=False),
                         "test": evaluate(model, tok, frames_test[l], args.eval_batch, args.max_new_tokens,
                                          keep_records=True),
                         "steps": total, "first_loss": losses[0] if losses else None,
                         "last_loss": float(np.mean(losses[-20:])) if losses else None}
        log.write(json.dumps({"p2_client": c, "locale": l, "steps": total, "dev": per_client[c]["dev"]["accuracy"],
                              "test": per_client[c]["test"]["accuracy"],
                              "kept_modules": int(sum(1 for r in chosen_ranks[c] if r > 0))}) + "\n")
        log.flush()
        set_lam(None)

    def combine(split: str, evals: dict) -> dict:
        """Mean over the clients of each language (a language's score is the mean of its clients' scores)."""
        by_locale, records = {}, []
        for l in locales:
            cs = [c for c in range(len(clients)) if client_locales[c] == l]
            ex = float(np.mean([evals[c][split]["by_locale"][l]["exact"] for c in cs]))
            it = float(np.mean([evals[c][split]["by_locale"][l]["intent"] for c in cs]))
            by_locale[l] = {"exact": ex, "intent": it, "n": evals[cs[0]][split]["by_locale"][l]["n"]}
            if split == "test":
                recs = [evals[c][split]["records"] for c in cs]
                for k, r in enumerate(recs[0]):
                    records.append({"locale": l, "id": r["id"], "exact": float(np.mean([rr[k]["exact"] for rr in recs])),
                                    "intent": float(np.mean([rr[k]["intent"] for rr in recs]))})
        res = {"accuracy": float(np.mean([v["exact"] for v in by_locale.values()])),
               "intent_accuracy": float(np.mean([v["intent"] for v in by_locale.values()])), "by_locale": by_locale}
        if split == "test":
            res["records"] = records
        return res

    base_by_lang = {l: {"dev": base_eval[l]["dev"], "test": base_eval[l]["test"]} for l in locales}
    base_combined = {}
    for split in ("dev", "test"):
        bl = {l: base_by_lang[l][split]["by_locale"][l] for l in locales}
        base_combined[split] = {"accuracy": float(np.mean([v["exact"] for v in bl.values()])), "by_locale": bl}
        if split == "test":
            base_combined[split]["records"] = [r for l in locales for r in base_by_lang[l]["test"]["records"]]
    result = {"arm": args.arm, "fedp2eft": args.fedp2eft, "lr": args.lr, "p2_lr": args.p2_lr, "rounds": 0,
              "base": str(src), "p2": {k: getattr(args, k) for k in vars(args) if k.startswith("p2_")},
              "dev": combine("dev", per_client), "test": combine("test", per_client),
              "dev_base": base_combined["dev"], "test_base": base_combined["test"],
              "stage1_steps": stage1_steps, "personal_steps": pers_steps,
              "kept_ranks": {str(c): r for c, r in chosen_ranks.items()},
              "per_client": {str(c): {"locale": client_locales[c], "steps": v["steps"], "dev": v["dev"]["accuracy"],
                                      "test": v["test"]["accuracy"], "first_loss": v["first_loss"],
                                      "last_loss": v["last_loss"]} for c, v in per_client.items()}}
    result["seconds"] = time.time() - started
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "status.json").write_text(json.dumps({"status": "COMPLETE", "dev": result["dev"]["accuracy"],
                                                 "test": result["test"]["accuracy"], "seconds": result["seconds"]}))
    print(json.dumps({"fedp2eft": args.fedp2eft, "p2_lr": args.p2_lr, "dev": result["dev"]["accuracy"],
                      "test": result["test"]["accuracy"], "base_test": result["test_base"]["accuracy"]}))
