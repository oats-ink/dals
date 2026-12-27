#!/usr/bin/env python3
"""Federated MASSIVE semantic parsing on a decoder LM, clients split by locale (ACL follow-up, development).

The centralized check (massive_parse_headroom.py) measures what freezing A costs without federation.  On RoBERTa
the gap between a frozen random basis and FedIT only opened up under federated label skew, so this script repeats
the comparison with clients that each hold one locale (language skew), in one process: the frozen base model is
loaded once and every client trains the shared adapter starting from the global state.

  random      FFA-LoRA: A frozen random row-orthonormal, clients train and upload B; aggregation is exact
  focus       FoCuS: A frozen, top-r generalized eigenvectors of (Gbar^T Gbar, Sigma_x) with A Sigma A^T = c^2 I;
              statistics pooled over all clients' calibration examples (the exact-statistics oracle of the
              protocol; the sketched version only approximates it)
  gradenergy  A frozen, top-r eigenvectors of Gbar^T Gbar (row-orthonormal)
  fedit       FedIT: clients train A and B, the server averages A and B separately

Aggregation weights (--weighting): size (FedAvg, weight = examples); coverage (weight = examples x
(nll_sent of the client's locale / mean over locales)^beta, where nll_sent is the base model's NLL of the parallel
sentence from massive_lang_proxy.py, a training-free estimate of how poorly the base model covers the locale, which
predicts the per-locale cost of freezing A); loss (q-FFL-style dynamic baseline: weight = examples x (loss of the
global model on the client's first local batch)^q).

Server aggregation (--aggregation), all on the (weighted) uploads of the sampled clients:
  fedavg   weighted average
  mifa     MIFA-style memory (Gu et al., NeurIPS 2021): the server keeps every client's latest upload and averages
           the latest uploads of all clients seen so far, so absent clients keep contributing
  fedfv    FedFV-style projection (Wang et al., IJCAI 2021): pairwise conflicting uploads are projected (PCGrad), then
           the average is projected off the latest uploads of absent clients it conflicts with (last --fv-tau rounds),
           and rescaled to the norm of the plain average
  protect  coverage-targeted protection (this work): locales whose parallel-sentence NLL (--proxies) is above the mean
           are protected; the server keeps the span of each protected locale's last --protect-history uploads, and in a
           round where a protected locale has no sampled client the average is projected off that span

Client sampling (--sampling), --sample clients per round without replacement:
  uniform          every client equally likely
  coverage         uniform for the first --sampling-start rounds, then with probability proportional to
                   (nll_sent of the client's locale / mean)^--sampling-gamma (needs --proxies): participation moves to
                   the locales the base model covers worst, which converge slowest, once the others have converged
  coverage_static  the coverage probabilities from round 1
  poc              Power-of-choice (Cho et al., AISTATS 2022): draw --poc-d candidates uniformly, keep the --sample with
                   the highest loss of the global model on one local batch

Server-side anchoring (--anchor-steps K > 0; this work): the server holds unlabeled parallel utterances (MASSIVE train
ids that no client holds, as a stand-in for a public parallel corpus such as Flores) in English and in the anchored
locales (parallel-sentence NLL above the mean of the run's locales).  After each round's aggregation it decodes the
intent of the English utterances with the current global model, and runs K AdamW steps (--anchor-lr) training the
adapter to produce that intent (and the separator) for the parallel utterance in an anchored locale: the intent label
is language independent, so the model's English competence becomes a pseudo-label for the locales it covers worst.
No client-side change and no extra client traffic.  --anchor-mode agree also uses the model's own parse of the anchored
utterance when its intent agrees with the English one (full intent-and-slot pseudo-label, ending with EOS) and falls
back to the English intent otherwise.  --anchor-weight w applies only w of the server's change (the server acts as one
more client: w ~ 1 / (sampled clients + 1)); w = 1 applies all of it.

Coverage-adaptive local computation (--low-coverage-steps N): clients whose locale's parallel-sentence NLL is above the
mean of the run's locales run N local steps instead of --local-steps; aggregation weights are unchanged, so the larger
uploads of the low-coverage clients add progress without shrinking anyone else's share; traffic is unchanged.

Closed-form allocation (--alloc-budget B > 0; the method, see docs/acl/CALC_DERIVATION.md): local steps per round of the
clients of locale l are the minimizer of the macro-averaged excess-risk bound
    sum_l  D_l^2 / (eta rho T_l)  +  L^2 eta rho T_l / n_l      (convex SGD rate + uniform-stability gap)
under the compute budget  mean_l s_l = B * --local-steps  and the floor s_l >= --alloc-floor, with D_l^2 estimated by
the coverage gap Delta_l = nll_sent_l - min_k nll_sent_k:
    s_l = max(floor, sqrt(Delta_l n_l / (kappa1 + kappa2 n_l)))
kappa2 is fixed by the budget (exact water-filling when kappa1 = 0: s_l = max(floor, g sqrt(Delta_l)); bisection on
kappa2 otherwise) and kappa1 = --alloc-kappa1 weighs the stability term (0: the data-rich limit).  --alloc-alpha
replaces the square root by Delta_l^alpha (alpha = 1 / (1 + rate exponent); 0.5 for the O(1/T) rate).

Continuous version (--coverage-steps-gamma g > 0): local steps = round(--local-steps x max(1, nll_sent / mean)^g),
capped at --coverage-steps-cap.  Dynamic control (--loss-adaptive-steps N): a client runs N local steps instead of
--local-steps when the loss of the global model on its first local batch is above the running mean of such losses over
all client visits so far (needs no proxy, but needs the loss, which per-token losses confound across tokenizations).

Local learning-rate scaling (--lr-coverage-gamma g > 0, a control): a client's local learning rate is multiplied by
max(1, nll_sent / mean)^g, so the low-coverage locales take larger local steps and nobody else changes.

Federated-LoRA baselines: --aggregation flora (FLoRA, NeurIPS 2024: exact stacked aggregation merged into the weights,
fresh adapters every round), --aggregation flexlora (FlexLoRA, NeurIPS 2024: weighted mean of the clients' B A,
truncated back to rank r by SVD), --personalize fedsa (FedSA-LoRA, ICLR 2025: A shared, B kept by each client;
each client is evaluated with its own adapter on its locale and the scores are averaged).

Language-personalized baselines (--personalize, FedIT arm only; evaluation uses each locale's own adapter):
  fedlfc  FedLFC (Guo et al., Findings of NAACL 2024): one LoRA adapter per language family (Germanic en/de, Celtic cy,
          Sino-Tibetan zh, Kra-Dai th, Austronesian id, Niger-Congo sw, Afro-Asiatic am), FedAvg within each family
  mulaf   MuLA-F (Li et al., EMNLP 2025) in its monolingual-client form: the A factor is aggregated per language
          center and the B factor over all clients; with one language per client the paper's per-language SVD mask
          keeps every component, so it is omitted; --mulaf-orth adds its orthogonality penalty between the client's
          A and the other language centers' A (lambda sum ||A A_k'^T||_F^2)

Language-specific pooling (--personalize pool, this work): one global adapter (A and B) moves by the average update
of all sampled clients, as in FedIT; in addition every language keeps a residual on its A factor that accumulates
(1 - lambda_l) of the deviation of its own clients' mean A update from that average, and its clients start from (global
A + residual, global B).  Averaging applies a direction that only one language needs at its share of the aggregate;
the residual applies it at full strength while the shared progress still reaches every language.  lambda_l is
--pool-lambda (0: keep the whole deviation, 1: FedIT), or with --pool-eb the empirical-Bayes (James-Stein) shrinkage
of the residual the language accumulates over training: if each deviation is a language-specific drift beta plus noise
of variance tau^2, the residual sums H_l of them (H_l = expected participations of the language over all rounds), and
the constant lambda minimizing |lambda H beta|^2 + (1 - lambda)^2 H tau^2 is 1 / (1 + H_l snr_l), snr = |beta|^2 / tau^2,
estimated from the running means S = <d_t, d_t-1> and Q = (|d_t|^2 + |d_t-1|^2) / 2 over the language's consecutive
participations as max(0, S) / (Q - max(0, S)) (lambda = 1 until the language has two participations).
Ablations: --pool-factor b / ab keeps the residual on B / on both factors instead of A; --pool-myopic sets H_l = 1
(per-round shrinkage).  --pool-cross (implies --pool-eb) estimates |beta|^2 from deviations of two *different* clients of
the language (their memorization of their own data is independent, what the language needs is shared): S = running mean
of <e_i, e_j> over pairs of clients i != j of the language (e_j the latest deviation of client j), Q = running mean of
|e_i|^2, e_i = (client i's update) - (average update).  --pool-split: every client alternates between two fixed halves of
its data from one participation to the next, so consecutive deviations of a language never share examples (the noise
independence that the shrinkage assumes holds by construction; what a client memorizes does not repeat).
--pool-val V: every client holds out V of its training examples; whenever a language is sampled, its residual is
rescaled by the c in [0, 1] that minimizes the language's held-out loss along the line from the shared adapter
(c = 0) to the full residual (c = 1), from a parabola through c = 0, 1/2, 1 (closed-form vertex).  This is the risk
that the shrinkage stands in for; it differs from the parameter error only when clients memorize their data.
--pool-gate (with --pool-val): instead, every new kept deviation (1 - lambda) d is itself scaled by the c in [0, 1] that
minimizes the language's held-out loss of (A + r + c (1 - lambda) d, B), from the same three-point parabola; a
deviation that only repeats what the clients memorized does not lower the held-out loss and is not accumulated.  Evaluation uses each language's adapter.

Server optimizer: the global adapter moves by --server-lr x (aggregate), or with --server-momentum m by
--server-lr x v, v <- m v + aggregate (FedAvgM, Hsu et al. 2019); defaults (1, 0) are plain FedAvg.  --server-adam
uses Adam on the aggregate as the pseudo-gradient (FedAdam, Reddi et al., ICLR 2021) with step --server-lr.
--prox-mu adds (mu / 2) ||theta - theta_global||^2 to every local loss (FedProx, Li et al., MLSys 2020).

--track logs, every round, the teacher-forced parse loss of the global model on a fixed dev subset per locale
(before round 1 too) and, per sampled client, the norm of its upload, its cosine with the aggregate, the share of it
the aggregate keeps (<d_i, d> / <d_i, d_i>), and its first and last local losses: enough to tell slow learning,
forgetting between participations and cancellation in the average apart per locale.

Per round every sampled client runs --local-steps AdamW steps (fresh optimizer state each round) from the global
adapter, and uploads its change.  --budget < 1 compresses each upload with Top-k (largest magnitudes of the
flattened change, FP16 values and int32 indices) plus client-side error feedback; the downlink is dense.  The
global learning rate follows a cosine over rounds.  Dev exact match (fixed stratified subset of the official dev
partition) every --eval-every rounds; test once at the end.

Usage:
  PYTHONPATH=src python scripts/acl_generation/fed_massive_parse.py --model <dir> --data-dir data/massive-1.0/data \
      --out runs/fed_massive/focus_lr1e-3 --arm focus --lr 1e-3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dals.basis import orthonormalize_rows
from dals.centralized import (LoRALinear, collate, encode, evaluate, load, prompt,
                              statistics_bases, targets)


VAL_BY_LANG: dict = {}  # --pool-val: held-out training examples (indices into the encoded list) per language
JOIN: dict = {}  # --join: locale -> first round in which its clients can be sampled
PROBE_TEXT: dict = {}  # --pool-eval-route: the distance probe's parallel sentences per locale (server side)
MODULE_KEYS: list = []  # (layer.projection, scale) of every adapted module, in the order of params (B, A per module)


def flat(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


class MergedLoRALinear(LoRALinear):
    """LoRA plus a dense fp32 update merged from earlier rounds (FLoRA, Wang et al., NeurIPS 2024)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("merged", torch.zeros(self.base.out_features, self.base.in_features,
                                                   device=self.base.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) + F.linear(x, self.merged.to(x.dtype))


def product_factors(bs: list[torch.Tensor], as_: list[torch.Tensor], ws: list[float]):
    """Weighted mean of B_i A_i as (Bc, Ac) with mean = Bc @ Ac, without forming the dense matrix."""
    total = float(sum(ws))
    bc = torch.cat([b.float() * (w / total) for b, w in zip(bs, ws)], dim=1)
    ac = torch.cat([a.float() for a in as_], dim=0)
    return bc, ac


def truncated_factors(bc: torch.Tensor, ac: torch.Tensor, rank: int):
    """Best rank-r approximation U_r S_r V_r^T of bc @ ac via QR of the thin factors (FlexLoRA's server SVD)."""
    qb, rb = torch.linalg.qr(bc)
    qa, ra = torch.linalg.qr(ac.T)
    u, sv, vh = torch.linalg.svd(rb @ ra.T)
    return qb @ u[:, :rank], sv[:rank], qa @ vh[:rank].T


def unflat(vector: torch.Tensor, like: list[torch.Tensor]) -> list[torch.Tensor]:
    out, start = [], 0
    for t in like:
        out.append(vector[start : start + t.numel()].view_as(t))
        start += t.numel()
    return out


def main() -> None:
    global load, encode, evaluate, prompt
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=["random", "focus", "gradenergy", "fedit"], required=True)
    ap.add_argument("--task", choices=["massive", "xlsum", "aya", "wikiann", "tydiqa"], default="massive",
                    help="xlsum: one-sentence summarization (xlsum_task.py), --data-dir points at the XL-Sum root; "
                         "aya: instruction tuning on the Aya Dataset (aya_task.py), --data-dir at its snapshot")
    ap.add_argument("--locales", default="en-US,de-DE,sw-KE,th-TH")
    ap.add_argument("--clients-per-locale", type=int, default=3)
    ap.add_argument("--locale-clients", default="",
                    help="imbalanced federation: 'loc:n,...' overrides --clients-per-locale for these languages")
    ap.add_argument("--locale-keep", default="",
                    help="imbalanced federation: 'loc:f,...' keeps a fixed random share f of these languages' training data")
    ap.add_argument("--sample", type=int, default=6, help="clients per round")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local-steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=8,
                    help="gradient accumulation within a local step (the loss is still normalized by the batch's "
                         "tokens); runs before 2026-10-28 15:35 used one pass of 16, equal up to float rounding")
    ap.add_argument("--budget", type=float, default=1.0, help="uplink Top-k fraction; 1 = dense")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=361)
    ap.add_argument("--basis-seed", type=int, default=20260910)
    ap.add_argument("--dev-per-locale", type=int, default=125)
    ap.add_argument("--train-per-locale", type=int, default=None, help="subsample the train partition per locale")
    ap.add_argument("--test-per-locale", type=int, default=None, help="subsample the test partition per locale")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--calib", type=int, default=512)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--weighting", choices=["size", "coverage", "loss"], default="size")
    ap.add_argument("--beta", type=float, default=1.0, help="exponent of the coverage factor")
    ap.add_argument("--q", type=float, default=1.0, help="exponent of the loss factor")
    ap.add_argument("--proxies", default=None, help="proxies.jsonl of massive_lang_proxy.py (for --weighting coverage)")
    ap.add_argument("--aggregation", choices=["fedavg", "mifa", "fedfv", "protect", "flora", "flexlora"], default="fedavg")
    ap.add_argument("--fv-tau", type=int, default=10)
    ap.add_argument("--sampling", choices=["uniform", "coverage", "coverage_static", "poc"], default="uniform")
    ap.add_argument("--sampling-gamma", type=float, default=3.0)
    ap.add_argument("--sampling-start", type=int, default=15)
    ap.add_argument("--poc-d", type=int, default=12)
    ap.add_argument("--anchor-steps", type=int, default=0)
    ap.add_argument("--anchor-lr", type=float, default=1e-3)
    ap.add_argument("--anchor-batch", type=int, default=16)
    ap.add_argument("--anchor-pool", type=int, default=1000, help="parallel ids held by the server")
    ap.add_argument("--anchor-mode", choices=["intent", "agree"], default="intent")
    ap.add_argument("--anchor-weight", type=float, default=1.0)
    ap.add_argument("--lr-coverage-gamma", type=float, default=0.0)
    ap.add_argument("--low-coverage-steps", type=int, default=0)
    ap.add_argument("--coverage-steps-gamma", type=float, default=0.0)
    ap.add_argument("--coverage-steps-cap", type=int, default=60)
    ap.add_argument("--loss-adaptive-steps", type=int, default=0)
    ap.add_argument("--step-normalize", action="store_true",
                    help="FedNova-style aggregation (Wang et al., NeurIPS 2020): each upload is divided by its local steps and "
                         "the weighted mean is rescaled by the round's weighted mean step count, so clients that run more "
                         "steps do not gain aggregation weight (main loop only)")
    ap.add_argument("--alloc-budget", type=float, default=0.0)
    ap.add_argument("--alloc-floor", type=float, default=20.0)
    ap.add_argument("--alloc-alpha", type=float, default=0.5)
    ap.add_argument("--alloc-cap", type=float, default=0.0, help="> 0: upper bound on any language's local steps")
    ap.add_argument("--alloc-kappa1", type=float, default=0.0)
    ap.add_argument("--server-lr", type=float, default=1.0)
    ap.add_argument("--server-momentum", type=float, default=0.0)
    ap.add_argument("--server-adam", action="store_true")
    ap.add_argument("--personalize", choices=["none", "fedlfc", "mulaf", "fedsa", "pool", "ditto"], default="none")
    ap.add_argument("--ditto-lambda", type=float, default=0.1,
                    help="L2 regularization strength toward the global adapter for Ditto (Li et al., ICML 2021)")
    ap.add_argument("--ditto-steps", type=int, default=0,
                    help="personalized local steps per round for Ditto (0: same as --local-steps)")
    ap.add_argument("--pool-lambda", type=float, default=0.0)
    ap.add_argument("--pool-eb", action="store_true")
    ap.add_argument("--pool-auto", choices=["none", "excess", "switch"], default="none",
                    help="automatic small-data memorization guard for DALS residuals: "
                         "excess subtracts the well-covered memorization floor (rho_seq - rho_cross on high-coverage "
                         "languages) floored by cross-client SNR; switch falls back to unbiased cross-client SNR "
                         "when well-covered languages' mean consecutive pooling share drops below 0.5")
    ap.add_argument("--pool-factor", choices=["a", "b", "ab"], default="a")
    ap.add_argument("--pool-myopic", action="store_true")
    ap.add_argument("--pool-cross", action="store_true")
    ap.add_argument("--pool-split", action="store_true")
    ap.add_argument("--pool-val", type=int, default=0, help="held-out examples per client for the residual's risk check")
    ap.add_argument("--pool-gate", action="store_true")
    ap.add_argument("--pool-eval-shared", action="store_true",
                    help="also test every language with its residual removed (shared adapter only), for analysis")
    ap.add_argument("--save-adapters", action="store_true", help="save the final global adapter (adapters.pt)")
    ap.add_argument("--amplify", choices=["none", "weight", "scale"], default="none",
                    help="1.00x controls of the steps (with --alloc-budget): every client runs --local-steps, and the server "
                         "weights (weight; weighted average) or scales (scale; plain FedAvg weights) each client's update by "
                         "the ratio of its DALS steps to --local-steps")
    ap.add_argument("--fedp2eft", choices=["none", "fedp2eft", "lora"], default="none",
                    help="FedP^2EFT (Lee et al., AAAI 2026) personalization on top of a saved base adapter "
                         "(--load-adapters; see fedp2eft.py); lora: the same personalization with a plain rank-budget LoRA")
    ap.add_argument("--load-adapters", default="",
                    help="adapters.pt of a FedIT run, or the directory of a DALS run with adapters_<locale>.pt")
    ap.add_argument("--p2-rounds", type=int, default=50, help="federated rounds of the personalization strategy generator")
    ap.add_argument("--p2-sample", type=int, default=0, help="clients per PSG round (0: --sample)")
    ap.add_argument("--p2-stage1-steps", type=int, default=20, help="BT-LoRA steps per sampled client (Stage 1)")
    ap.add_argument("--p2-stage2-steps", type=int, default=10, help="PSG regression steps per sampled client (Stage 2)")
    ap.add_argument("--p2-rinit", type=int, default=16, help="BT-LoRA ranks per module before selection (2 x budget)")
    ap.add_argument("--p2-budget", type=int, default=8, help="kept ranks per module on average (budget x modules in all)")
    ap.add_argument("--p2-epochs", type=float, default=2.0, help="personalization epochs over the client's data")
    ap.add_argument("--p2-lr", type=float, default=1e-4, help="learning rate of A and B (Stage 1 and personalization)")
    ap.add_argument("--p2-bt-lr", type=float, default=1e-2, help="learning rate of the rank scales lambda (Stage 1)")
    ap.add_argument("--p2-alpha-s", type=float, default=100.0, help="weight of the significance (Laplace) term")
    ap.add_argument("--p2-alpha-p", type=float, default=0.01, help="weight of the sparsity (Gamma hyper-prior) term")
    ap.add_argument("--join", default="", help="late-joining locales, e.g. am-ET:25 (clients sampled from that round on)")
    ap.add_argument("--pool-eval-swap", type=int, default=0,
                    help="> 0: test examples per locale on which every language is also evaluated with every other "
                         "language's residual and with none (pool only)")
    ap.add_argument("--pool-eval-route", action="store_true",
                    help="pool only: also evaluate the test set with the residual chosen by a character n-gram language "
                         "identifier fit on the distance probe's 200 parallel sentences per language")
    ap.add_argument("--primary-share", type=float, default=1.0,
                    help="< 1: mixed-language clients (MuLA-F's setting): each client draws this share of its data from "
                         "its primary language and the rest equally from the next two languages in --locales order "
                         "(offset by the client index); DALS then uses the client's data-weighted distance")
    ap.add_argument("--mulaf-orth", type=float, default=0.0)
    ap.add_argument("--prox-mu", type=float, default=0.0)
    ap.add_argument("--protect-history", type=int, default=4)
    ap.add_argument("--track", action="store_true", help="per-round per-locale dev loss and per-client update statistics")
    ap.add_argument("--track-per-locale", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="2 rounds of 2 steps, 16 dev / test examples per locale")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists() and json.loads((out / "status.json").read_text()).get("status") == "COMPLETE":
        print("already complete", out)
        return
    if args.task == "xlsum":
        from dals.tasks import xlsum as xlsum_task
        load, encode, evaluate, prompt = xlsum_task.load, xlsum_task.encode, xlsum_task.evaluate, xlsum_task.prompt
    elif args.task == "aya":
        from dals.tasks import aya as aya_task
        load, encode, evaluate, prompt = aya_task.load, aya_task.encode, aya_task.evaluate, aya_task.prompt
    elif args.task == "wikiann":
        from dals.tasks import wikiann as wikiann_task
        load, encode, evaluate, prompt = wikiann_task.load, wikiann_task.encode, wikiann_task.evaluate, wikiann_task.prompt
    elif args.task == "tydiqa":  # --data-dir at the output of scripts/prepare_tydiqa.py
        from dals.tasks import tydiqa as tydiqa_task
        load, encode, evaluate, prompt = tydiqa_task.load, tydiqa_task.encode, tydiqa_task.evaluate, tydiqa_task.prompt
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    started = time.time()
    if args.smoke:
        args.rounds, args.local_steps, args.eval_every = 2, 2, 1

    locales = args.locales.split(",")
    data = load(Path(args.data_dir), locales)
    train = data[data.partition == "train"]
    if args.train_per_locale:
        # Same subsample as massive_parse_headroom.py --train-per-locale.
        train = train.groupby("locale", group_keys=False).apply(
            lambda g: g.sample(n=min(args.train_per_locale, len(g)), random_state=20261029))
    train = train.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    dev = (data[data.partition == "dev"].groupby("locale", group_keys=False)
           .apply(lambda g: g.sample(n=min(args.dev_per_locale, len(g)), random_state=20261028))
           .reset_index(drop=True))
    test = data[data.partition == "test"]
    if args.test_per_locale:
        test = test.groupby("locale", group_keys=False).apply(
            lambda g: g.sample(n=min(args.test_per_locale, len(g)), random_state=20261030))
    test = test.reset_index(drop=True)
    for item in filter(None, args.join.split(",")):
        loc_, rnd_ = item.split(":")
        JOIN[loc_] = int(rnd_)
    if args.pool_eval_route:  # same 200 ids as massive_lang_proxy.py
        en_ = load(Path(args.data_dir), ["en-US"])
        en_ = en_[en_.partition == "train"].set_index("id")
        probe_ids = set(en_.sample(n=200, random_state=20261028).index)
        tr_ = data[(data.partition == "train") & data.id.isin(probe_ids)]
        for loc_, g_ in tr_.groupby("locale"):
            PROBE_TEXT[loc_] = g_.utt.tolist()
    if args.smoke:
        dev = dev.groupby("locale", group_keys=False).head(16).reset_index(drop=True)
        test = test.groupby("locale", group_keys=False).head(16).reset_index(drop=True)

    try:
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists())
    except (ValueError, ImportError):  # Mistral v0.3: add_prefix_space forces a rebuild from the SentencePiece model;
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=Path(args.model).exists(), add_prefix_space=None)  # tokenizer.json has it
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=Path(args.model).exists()).to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    encoded = [encode(tok, row, args.max_length) for row in train.itertuples()]
    proxy_all = ({r["locale"]: r["nll_token"] * r["fertility"] for r in map(json.loads, open(args.proxies))}
                 if args.proxies else {})
    anchor_locales, anchor_pool = [], {}
    if args.anchor_steps > 0:
        mean_a = float(np.mean([proxy_all[l] for l in locales]))
        anchor_locales = sorted(l for l in locales if proxy_all[l] > mean_a)
        full_train = data[data.partition == "train"]
        held = set(train.id)
        free_ids = sorted(set(full_train.id) - held)
        pool_ids = set(np.random.default_rng(20261031).choice(free_ids, size=min(args.anchor_pool, len(free_ids)),
                                                              replace=False).tolist())
        for l in ["en-US"] + anchor_locales:
            g = full_train[(full_train.locale == l) & full_train.id.isin(pool_ids)].sort_values("id")
            anchor_pool[l] = dict(zip(g.id, g.utt))
        common = sorted(set.intersection(*(set(v) for v in anchor_pool.values())))
        anchor_pool = {l: [v[i] for i in common] for l, v in anchor_pool.items()}
        (out / "anchor.json").write_text(json.dumps({"locales": anchor_locales, "pairs": len(common)}))
    track_rows = {loc: [encode(tok, row, args.max_length) for row in g.head(args.track_per_locale).itertuples()]
                  for loc, g in dev.groupby("locale")} if args.track else {}

    @torch.no_grad()
    def track_loss() -> dict:
        was = model.training
        model.eval()
        out_loss = {}
        for loc, rows in track_rows.items():
            total = count = 0.0
            for m0 in range(0, len(rows), 8):
                batch = collate(rows[m0 : m0 + 8], tok.pad_token_id, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                labels = batch["labels"][:, 1:]
                total += float(F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                               ignore_index=-100, reduction="sum"))
                count += float((labels != -100).sum())
            out_loss[loc] = total / count
        model.train(was)
        return out_loss

    clients, client_mix = [], []
    if args.primary_share < 1:
        # Every language is primary for clients_per_locale clients and secondary for 2 * clients_per_locale clients,
        # so each pool is used up exactly: primary p * n, each secondary (1 - p) / 2 * n per client.
        pools = {l: np.flatnonzero(train.locale.values == l).tolist() for l in locales}
        per_client = {l: len(pools[l]) // args.clients_per_locale for l in locales}
        k = len(locales)
        for i, locale in enumerate(locales):
            for j in range(args.clients_per_locale):
                secondary = [locales[(i + 1 + j) % k], locales[(i + 2 + j) % k]]
                n = per_client[locale]
                take = {locale: int(args.primary_share * n)}
                for l in secondary:
                    take[l] = take.get(l, 0) + int((1 - args.primary_share) / 2 * n)
                shard = []
                for l, m in take.items():
                    shard += pools[l][:m]
                    pools[l] = pools[l][m:]
                clients.append(shard)
                client_mix.append({l: m / len(shard) for l, m in take.items()})
    else:
        n_cl = {l: args.clients_per_locale for l in locales}
        n_cl.update({k: int(v) for k, v in (x.split(":") for x in args.locale_clients.split(",") if x)})
        keep = {k: float(v) for k, v in (x.split(":") for x in args.locale_keep.split(",") if x)}
        for locale in locales:
            idx = np.flatnonzero(train.locale.values == locale)
            if locale in keep:  # fewer data holders and less data for this language
                idx = np.sort(np.random.default_rng(20261104).choice(idx, size=int(round(keep[locale] * len(idx))),
                                                                      replace=False))
            clients.extend([shard.tolist() for shard in np.array_split(idx, n_cl[locale])])
            client_mix.extend([{locale: 1.0}] * n_cl[locale])
    weights = np.array([len(c) for c in clients], dtype=float)
    if args.primary_share < 1:
        assert not args.locale_clients and not args.locale_keep, "imbalanced federations use single-language clients"
        client_locales = [locale for locale in locales for _ in range(args.clients_per_locale)]  # primary language
    else:
        client_locales = [locale for locale in locales for _ in range(n_cl[locale])]
    if args.personalize == "pool" and args.pool_val > 0:  # each client keeps a few of its examples for validation
        for c_, ids in enumerate(clients):
            ids = list(np.array(ids)[np.random.default_rng(20261105 + c_).permutation(len(ids))])
            VAL_BY_LANG.setdefault(client_locales[c_], []).extend(int(i) for i in ids[:args.pool_val])
            clients[c_] = sorted(int(i) for i in ids[args.pool_val:])
        weights = np.array([len(c) for c in clients], dtype=float)
    factor = np.ones(len(clients))
    if args.weighting == "coverage":
        proxy = {r["locale"]: r["nll_token"] * r["fertility"] for r in map(json.loads, open(args.proxies))}
        mean = float(np.mean([proxy[l] for l in locales]))
        factor = np.array([(proxy[l] / mean) ** args.beta for l in client_locales])
    (out / "clients.json").write_text(json.dumps(
        [{"client": i, "locale": locale, "examples": len(clients[i]), "coverage_factor": float(factor[i]),
          "mix": client_mix[i]} for i, locale in enumerate(client_locales)], indent=1))

    mods = targets(model)
    if args.arm in ("focus", "gradenergy"):
        calib = np.random.default_rng(args.seed + 1).choice(len(encoded), size=min(args.calib, len(encoded)), replace=False)
        bases, diag = statistics_bases(model, tok, [encoded[i] for i in calib], args.rank, args.ridge, 8, device,
                                       energy=args.arm == "gradenergy")
        (out / "basis_diagnostics.json").write_text(json.dumps(diag, indent=1))
    lora = []
    for k, (index, name, module) in enumerate(mods):
        if args.arm == "fedit":
            a = torch.empty(args.rank, module.in_features)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        elif args.arm == "random":
            g = torch.Generator().manual_seed(args.basis_seed + k)
            a = orthonormalize_rows(torch.randn(args.rank, module.in_features, generator=g, dtype=torch.float64)).float()
        else:
            a = bases[k]
        cls = MergedLoRALinear if args.aggregation == "flora" else LoRALinear
        wrapped = cls(module, a, args.rank, args.alpha, train_a=args.arm == "fedit")
        setattr(model.model.layers[index].self_attn, name, wrapped)
        lora.append(wrapped)
    params = [p for m in lora for p in ([m.lora_b, m.lora_a] if args.arm == "fedit" else [m.lora_b])]
    numel = sum(p.numel() for p in params)
    k_up = numel if args.budget >= 1 else max(1, int(math.ceil(args.budget * numel)))
    up_bytes = 2 * numel if args.budget >= 1 else 6 * k_up
    residual = [torch.zeros(numel, device=device) for _ in clients]
    rng = np.random.default_rng(args.seed)
    memory: dict[int, tuple[int, torch.Tensor]] = {}  # client -> (round, latest upload), for mifa / fedfv
    seen_first: list[float] = []
    steps_by_locale = {l: 0 for l in locales}
    alloc_steps = {}
    if args.alloc_budget > 0:
        alloc_steps = closed_form_allocation(
            {l: proxy_all[l] for l in locales},
            {l: float(np.mean([len(clients[i]) for i, cl in enumerate(client_locales) if cl == l])) for l in locales},
            budget=args.alloc_budget * args.local_steps, floor=args.alloc_floor, alpha=args.alloc_alpha,
            kappa1=args.alloc_kappa1, cap=args.alloc_cap)
        if args.primary_share < 1:
            # Mixed-language clients: the same closed form over clients, with the data-weighted distance of each.
            alloc_client = closed_form_allocation(
                {str(c): sum(w * proxy_all[l] for l, w in client_mix[c].items()) for c in range(len(clients))},
                {str(c): float(len(clients[c])) for c in range(len(clients))},
                budget=args.alloc_budget * args.local_steps, floor=args.alloc_floor, alpha=args.alloc_alpha,
                kappa1=args.alloc_kappa1, cap=args.alloc_cap)
            alloc_steps = {"by_client": alloc_client}
        (out / "allocation.json").write_text(json.dumps(alloc_steps, indent=1))
    velocity = torch.zeros(numel, device=device) if args.server_momentum > 0 else None
    adam_m = torch.zeros(numel, device=device) if args.server_adam else None
    adam_v = torch.zeros(numel, device=device) if args.server_adam else None
    sample_p = None
    if args.sampling in ("coverage", "coverage_static"):
        proxy_s = {r["locale"]: r["nll_token"] * r["fertility"] for r in map(json.loads, open(args.proxies))}
        mean_s = float(np.mean([proxy_s[l] for l in locales]))
        sample_p = np.array([(proxy_s[l] / mean_s) ** args.sampling_gamma for l in client_locales])
        sample_p = sample_p / sample_p.sum()
        # Share of the sampling probability per locale (uniform would be 1 / number of locales each).
        (out / "sampling.json").write_text(json.dumps(
            {l: float(sum(sample_p[i] for i, cl in enumerate(client_locales) if cl == l)) for l in locales}, indent=1))

    @torch.no_grad()
    def candidate_loss(c: int) -> float:
        idx = rng.choice(clients[c], size=args.batch_size, replace=False)
        n_tok = sum(sum(1 for t in encoded[i][1] if t != -100) for i in idx)
        total = 0.0
        for m0 in range(0, len(idx), args.micro_batch):
            batch = collate([encoded[i] for i in idx[m0 : m0 + args.micro_batch]], tok.pad_token_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            total += float(F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                           batch["labels"][:, 1:].reshape(-1), ignore_index=-100, reduction="sum"))
        return total / n_tok
    protected: set[str] = set()
    history: dict[str, list[torch.Tensor]] = {}
    if args.aggregation == "protect":
        proxy = {r["locale"]: r["nll_token"] * r["fertility"] for r in map(json.loads, open(args.proxies))}
        mean = float(np.mean([proxy[l] for l in locales]))
        protected = {l for l in locales if proxy[l] > mean}
        history = {l: [] for l in protected}
        (out / "protected.json").write_text(json.dumps(sorted(protected)))
    log = (out / "log.jsonl").open("a")
    if args.fedp2eft != "none":
        assert args.load_adapters and args.arm == "fedit" and args.personalize == "none", "FedP2EFT needs a FedIT/DALS base"
        from dals.fedp2eft import run_fedp2eft
        run_fedp2eft(out, args, model, tok, mods, lora, clients, client_locales, encoded, dev, test, log, device, started,
                     locales, evaluate, collate)
        return
    print(json.dumps({"event": "training_start", "clients": len(clients), "numel": numel, "k_up": k_up,
                      "time": time.strftime("%H:%M:%S")}), flush=True)
    def run_anchor(rnd: int) -> dict:
        """K server steps of intent distillation from English to the anchored locales on the parallel pool."""
        a_rng = np.random.default_rng(args.seed * 1000 + rnd)
        start_state = [p.detach().clone() for p in params]
        a_opt = torch.optim.AdamW(params, lr=args.anchor_lr, weight_decay=0.0)
        agree_n = 0
        n_pairs = len(anchor_pool["en-US"])
        losses_a, kept_a = [], 0
        for _ in range(args.anchor_steps):
            pick = a_rng.choice(n_pairs, size=min(args.anchor_batch, n_pairs), replace=False)
            target = [anchor_locales[i] for i in a_rng.integers(0, len(anchor_locales), size=len(pick))]
            with torch.no_grad():
                model.eval()
                tok.padding_side = "left"
                enc = tok([prompt(anchor_pool["en-US"][i]) for i in pick], return_tensors="pt", padding=True,
                          add_special_tokens=False)
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    gen = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id,
                                         eos_token_id=tok.eos_token_id)
                own = None
                if args.anchor_mode == "agree":
                    enc_t = tok([prompt(anchor_pool[loc][i]) for i, loc in zip(pick, target)], return_tensors="pt",
                                padding=True, add_special_tokens=False)
                    enc_t = {k: v.to(device) for k, v in enc_t.items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out_t = model.generate(**enc_t, max_new_tokens=args.max_new_tokens, do_sample=False,
                                               pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                    own = tok.batch_decode(out_t[:, enc_t["input_ids"].shape[1]:], skip_special_tokens=True)
                tok.padding_side = "right"
                model.train()
            rows = []
            for row_i, (i, loc) in enumerate(zip(pick, target)):
                new = gen[row_i, enc["input_ids"].shape[1]:].tolist()
                cut = None
                for j in range(len(new)):
                    if "|" in tok.decode(new[: j + 1]):
                        cut = j + 1
                        break
                if cut is None:
                    continue
                p_ids = tok(prompt(anchor_pool[loc][i]), add_special_tokens=False).input_ids
                label = new[:cut]
                if own is not None:
                    en_intent = tok.decode(new[:cut]).split("|")[0].strip()
                    t_line = own[row_i].split("\n")[0]
                    t_intent, sep, t_rest = t_line.partition("|")
                    if sep and t_intent.strip() == en_intent and t_rest.strip():
                        label = tok(" " + " ".join(t_line.split()) + tok.eos_token, add_special_tokens=False).input_ids
                        agree_n += 1
                rows.append((p_ids + label, [-100] * len(p_ids) + label))
            if not rows:
                continue
            kept_a += len(rows)
            n_tok = sum(sum(1 for t in l if t != -100) for _, l in rows)
            a_opt.zero_grad(set_to_none=True)
            total = 0.0
            for m0 in range(0, len(rows), args.micro_batch):
                batch = collate(rows[m0 : m0 + args.micro_batch], tok.pad_token_id, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), batch["labels"][:, 1:].reshape(-1),
                                       ignore_index=-100, reduction="sum") / n_tok
                loss.backward()
                total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            a_opt.step()
            losses_a.append(total)
        if args.anchor_weight != 1.0:
            with torch.no_grad():
                for p, g in zip(params, start_state):
                    p.copy_(g + args.anchor_weight * (p - g))
        return {"anchor_loss": float(np.mean(losses_a)) if losses_a else None, "anchor_examples": kept_a,
                "anchor_agree": agree_n}

    total_up = total_down = 0
    dev_curve = []
    if args.track:
        log.write(json.dumps({"round": 0, "track": {"dev_loss": track_loss(), "clients": []}}) + "\n")
        log.flush()
    if args.step_normalize and (args.personalize != "none" or args.aggregation != "fedavg"):
        raise SystemExit("--step-normalize is implemented for plain FedAvg aggregation in the main loop only")
    if args.personalize != "none":
        MODULE_KEYS.extend((f"{index}.{name}", m.scale) for (index, name, _), m in zip(mods, lora))
        run_personalized(out, args, model, tok, params, clients, client_locales, weights, encoded, rng, dev, test, log,
                         device, numel, started, locales, alloc_steps, proxy_all)
        return
    model.train()
    for rnd in range(1, args.rounds + 1):
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (rnd - 1) / max(1, args.rounds - 1))))
        global_state = [p.detach().clone() for p in params]
        size = min(args.sample, len(clients))
        if args.sampling == "coverage_static" or (args.sampling == "coverage" and rnd > args.sampling_start):
            chosen = rng.choice(len(clients), size=size, replace=False, p=sample_p)
        elif args.sampling == "poc":
            cands = rng.choice(len(clients), size=min(args.poc_d, len(clients)), replace=False)
            was = model.training
            model.eval()
            cl = [(candidate_loss(int(c)), int(c)) for c in cands]
            model.train(was)
            chosen = np.array([c for _, c in sorted(cl, reverse=True)[:size]])
        else:
            if JOIN:
                eligible = np.array([c for c in range(len(clients)) if JOIN.get(client_locales[c], 1) <= rnd])
                chosen = rng.choice(eligible, size=min(size, len(eligible)), replace=False)
            else:
                chosen = rng.choice(len(clients), size=size, replace=False)
        agg = torch.zeros(numel, device=device)
        tau_acc = 0.0  # --step-normalize: weighted sum of local steps
        losses = []
        round_weight = {}
        kept = []
        ups = []
        for c in chosen:
            with torch.no_grad():
                for p, g in zip(params, global_state):
                    p.copy_(g)
            local_lr = lr
            if args.lr_coverage_gamma > 0:
                mean_c = float(np.mean([proxy_all[l] for l in locales]))
                local_lr = lr * max(1.0, proxy_all[client_locales[c]] / mean_c) ** args.lr_coverage_gamma
            opt = torch.optim.AdamW(params, lr=local_lr, weight_decay=0.0)
            n_local = args.local_steps
            if alloc_steps:
                n_local = (alloc_steps["by_client"][str(c)] if "by_client" in alloc_steps
                           else alloc_steps[client_locales[c]])
            if args.low_coverage_steps > 0 or args.coverage_steps_gamma > 0:
                mean_c = float(np.mean([proxy_all[l] for l in locales]))
                ratio_c = proxy_all[client_locales[c]] / mean_c
                if args.low_coverage_steps > 0 and ratio_c > 1:
                    n_local = args.low_coverage_steps
                if args.coverage_steps_gamma > 0:
                    n_local = min(args.coverage_steps_cap,
                                  int(round(args.local_steps * max(1.0, ratio_c) ** args.coverage_steps_gamma)))
            amp = 1.0
            if args.amplify != "none":  # same steps for everyone; the DALS step ratio acts on the server side instead
                assert alloc_steps, "--amplify needs --alloc-budget"
                amp = n_local / float(args.local_steps)
                n_local = args.local_steps
            step_in_round = 0
            while step_in_round < n_local:
                idx = rng.choice(clients[c], size=args.batch_size, replace=False)
                n_tok = sum(sum(1 for t in encoded[i][1] if t != -100) for i in idx)
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                for m0 in range(0, len(idx), args.micro_batch):
                    batch = collate([encoded[i] for i in idx[m0 : m0 + args.micro_batch]], tok.pad_token_id, device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                    shift = logits[:, :-1].float()
                    loss = F.cross_entropy(shift.reshape(-1, shift.shape[-1]), batch["labels"][:, 1:].reshape(-1),
                                           ignore_index=-100, reduction="sum") / n_tok
                    loss.backward()
                    loss_sum += float(loss.detach())
                if args.prox_mu > 0:
                    prox = 0.5 * args.prox_mu * sum(((p - g) ** 2).sum() for p, g in zip(params, global_state))
                    prox.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(loss_sum)
                if step_in_round == 0:
                    # Loss of the global model on this client's first batch (before any local update).
                    first_loss = losses[-1]
                    if args.loss_adaptive_steps > 0:
                        seen_first.append(first_loss)
                        if first_loss > float(np.mean(seen_first)):
                            n_local = args.loss_adaptive_steps
                step_in_round += 1
            steps_by_locale[client_locales[c]] += n_local
            if args.weighting == "loss":
                round_weight[c] = weights[c] * first_loss ** args.q
            else:
                round_weight[c] = weights[c] * factor[c]
            if args.amplify == "weight":
                round_weight[c] *= amp
            with torch.no_grad():
                delta = flat([p.detach() - g for p, g in zip(params, global_state)]).float()
                if args.budget < 1:
                    delta = delta + residual[c]
                    keep = torch.topk(delta.abs(), k_up, sorted=False).indices
                    sent = torch.zeros_like(delta)
                    sent[keep] = delta[keep].half().float()
                    residual[c] = delta - sent
                    delta = sent
                if args.amplify == "scale":
                    delta = delta * amp
                if args.step_normalize:
                    agg += round_weight[c] * delta / float(n_local)
                    tau_acc += round_weight[c] * float(n_local)
                else:
                    agg += round_weight[c] * delta
                ups.append((int(c), delta))
                if args.track:
                    kept.append((int(c), delta, first_loss, losses[-1]))
            total_up += up_bytes
        with torch.no_grad():
            agg /= float(sum(round_weight.values()))
            if args.step_normalize:
                agg *= tau_acc / float(sum(round_weight.values()))
            present = {client_locales[c] for c, _ in ups}
            if args.aggregation == "mifa":
                for c, d in ups:
                    memory[c] = (rnd, d)
                total_w = sum(weights[c] for c in memory)
                agg = sum(weights[c] * d for c, (_, d) in memory.items()) / float(total_w)
            elif args.aggregation == "fedfv":
                plain_norm = agg.norm()
                order = [d.clone() for _, d in ups]
                for i in range(len(order)):
                    for j, (_, dj) in enumerate(ups):
                        if i != j:
                            dot = order[i] @ dj
                            if dot < 0:
                                order[i] -= dot / (dj @ dj + 1e-30) * dj
                agg = sum(round_weight[c] * d for (c, _), d in zip(ups, order)) / float(sum(round_weight.values()))
                for c, d in ups:
                    memory[c] = (rnd, d)
                chosen_set = {c for c, _ in ups}
                for c, (r_seen, h) in memory.items():
                    if c not in chosen_set and rnd - r_seen <= args.fv_tau:
                        dot = agg @ h
                        if dot < 0:
                            agg -= dot / (h @ h + 1e-30) * h
                agg *= plain_norm / (agg.norm() + 1e-30)
            elif args.aggregation == "protect":
                for l in protected - present:
                    if history[l]:
                        basis = torch.linalg.qr(torch.stack(history[l], dim=1))[0]
                        agg -= basis @ (basis.T @ agg)
                for c, d in ups:
                    l = client_locales[c]
                    if l in protected:
                        history[l] = (history[l] + [d])[-args.protect_history:]
            if args.aggregation in ("flora", "flexlora"):
                # Product-level aggregation of the clients' full adapters (both factors trained, params = [B, A]*).
                assert args.arm == "fedit" and args.budget >= 1
                finals = {c: [g + d_ for g, d_ in zip(global_state, unflat(d, global_state))] for c, d in ups}
                ws = [float(round_weight[c]) for c, _ in ups]
                new_state = []
                for k, m in enumerate(lora):
                    bc, ac = product_factors([finals[c][2 * k] for c, _ in ups], [finals[c][2 * k + 1] for c, _ in ups], ws)
                    if args.aggregation == "flora":
                        # Exact aggregation (stacking), merged into the weights; fresh local adapters next round.
                        m.merged += m.scale * (bc @ ac)
                        a = torch.empty_like(m.lora_a)
                        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                        new_state += [torch.zeros_like(m.lora_b), a]
                    else:
                        u, sv, v = truncated_factors(bc, ac, args.rank)
                        root = sv.clamp_min(0).sqrt()
                        new_state += [u * root, root[:, None] * v.T]  # B A = best rank-r fit of the mean product
                for p_, v_ in zip(params, new_state):
                    p_.copy_(v_.to(p_.dtype))
                if args.aggregation == "flora":
                    total_down += 2 * numel * len(chosen) * (len(chosen) - 1)  # stacked factors of all sampled clients
                step = None
            else:
                step = agg
            if step is None:
                pass
            elif adam_m is not None:
                # Reddi et al. 2021 defaults: beta1 0.9, beta2 0.99, tau 1e-3; pseudo-gradient = -aggregate.
                adam_m.mul_(0.9).add_(0.1 * agg)
                adam_v.mul_(0.99).add_(0.01 * agg * agg)
                step = args.server_lr * adam_m / (adam_v.sqrt() + 1e-3)
            elif velocity is not None:
                velocity.mul_(args.server_momentum).add_(agg)
                step = velocity
            if step is not None and adam_m is None and (args.server_lr != 1.0 or velocity is not None):
                step = args.server_lr * step
            if step is not None:
                for p, g, d in zip(params, global_state, unflat(step, global_state)):
                    p.copy_(g + d)
        if args.anchor_steps > 0:
            anchor_log = run_anchor(rnd)
        total_down += 2 * numel * len(chosen)
        log.write(json.dumps({"round": rnd, "loss": float(np.mean(losses)), "lr": lr, "up_bytes": total_up,
                              "down_bytes": total_down, **(anchor_log if args.anchor_steps > 0 else {})}) + "\n")
        if args.track:
            with torch.no_grad():
                stats = [{"client": c, "locale": client_locales[c], "norm": float(dlt.norm()),
                          "cos": float(dlt @ agg / (dlt.norm() * agg.norm() + 1e-30)),
                          "kept": float(dlt @ agg / (dlt @ dlt + 1e-30)), "first_loss": fl, "last_loss": ll}
                         for c, dlt, fl, ll in kept]
            log.write(json.dumps({"round": rnd, "track": {"dev_loss": track_loss(), "agg_norm": float(agg.norm()),
                                                          "clients": stats}}) + "\n")
            del kept
        log.flush()
        if rnd % args.eval_every == 0 or rnd == args.rounds:
            d = last_dev = evaluate(model, tok, dev, args.eval_batch, args.max_new_tokens, keep_records=False)
            dev_curve.append({"round": rnd, "accuracy": d["accuracy"], "intent_accuracy": d["intent_accuracy"],
                              "by_locale": {k: v["exact"] for k, v in d["by_locale"].items()}, "up_bytes": total_up})
            log.write(json.dumps({"round": rnd, "dev_accuracy": d["accuracy"], "dev_intent": d["intent_accuracy"]}) + "\n")
            log.flush()
    result = {"arm": args.arm, "lr": args.lr, "budget": args.budget, "rounds": args.rounds, "dev_curve": dev_curve,
              "local_steps_by_locale": steps_by_locale, "local_steps_total": int(sum(steps_by_locale.values())),
              "dev": last_dev, "up_bytes": total_up, "down_bytes": total_down,
              "test": evaluate(model, tok, test, args.eval_batch, args.max_new_tokens, keep_records=True)}
    result["seconds"] = time.time() - started
    if args.save_adapters:
        # Final global adapter, one entry per wrapped module (layer index and projection name), for offline analysis.
        torch.save({f"{index}.{name}": {"a": m.lora_a.detach().cpu(), "b": m.lora_b.detach().cpu(), "scale": m.scale}
                    for (index, name, _), m in zip(mods, lora)}, out / "adapters.pt")
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "status.json").write_text(json.dumps({"status": "COMPLETE", "dev": result["dev"]["accuracy"],
                                                 "test": result["test"]["accuracy"], "seconds": result["seconds"]}))
    print(json.dumps({"arm": args.arm, "lr": args.lr, "dev": result["dev"]["accuracy"], "test": result["test"]["accuracy"]}))


def closed_form_allocation(nll_sent: dict, n: dict, budget: float, floor: float, alpha: float = 0.5,
                           kappa1: float = 0.0, cap: float = 0.0) -> dict:
    """Local steps per round per locale minimizing sum_l Delta_l / s_l + kappa1 s_l / n_l (in units where the budget
    multiplier is kappa2) subject to mean_l s_l = budget and s_l >= floor; returns integer steps (largest remainder).

    kappa1 = 0: s_l = max(floor, g Delta_l^alpha), with g found exactly over the sorted active set (water-filling).
    kappa1 > 0: s_l = max(floor, (Delta_l n_l / (kappa1 + kappa2 n_l))^alpha), kappa2 by bisection; if the
    unconstrained optimum (kappa2 = 0) already spends at most the budget it is returned as is.
    """
    locs = list(nll_sent)
    base = min(nll_sent.values())
    delta = {l: max(nll_sent[l] - base, 0.0) for l in locs}
    k = len(locs)
    if cap > 0 and kappa1 <= 0:
        # Box constraints floor <= s_l <= cap: the KKT solution is clip(g * Delta_l^alpha, floor, cap), with g set
        # by the budget (monotone in g, so bisection).
        w = {l: delta[l] ** alpha for l in locs}
        spend = lambda g: sum(min(cap, max(floor, g * w[l])) for l in locs)
        lo, hi = 0.0, 1.0
        while spend(hi) < budget * k and hi < 1e9:
            hi *= 2
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if spend(mid) < budget * k else (lo, mid)
        steps = {l: min(cap, max(floor, hi * w[l])) for l in locs}
    elif kappa1 <= 0:
        w = {l: delta[l] ** alpha for l in locs}
        order = sorted(locs, key=w.get, reverse=True)
        steps = {l: float(floor) for l in locs}
        for m in range(1, k + 1):
            act = order[:m]
            denom = sum(w[l] for l in act)
            if denom <= 0:
                break
            g = (budget * k - floor * (k - m)) / denom
            if all(g * w[l] >= floor for l in act) and all(g * w[l] < floor for l in order[m:]):
                steps = {l: (g * w[l] if l in act else float(floor)) for l in locs}
                break
    else:
        def spend(k2):
            return {l: max(floor, (delta[l] * n[l] / (kappa1 + k2 * n[l])) ** alpha) for l in locs}
        free = spend(0.0)
        if sum(free.values()) <= budget * k:
            steps = free
        else:
            lo, hi = 0.0, 1.0
            while sum(spend(hi).values()) > budget * k:
                hi *= 2
            for _ in range(100):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if sum(spend(mid).values()) > budget * k else (lo, mid)
            steps = spend(hi)
    ints = {l: int(np.floor(v)) for l, v in steps.items()}
    rest = int(round(sum(steps.values()))) - sum(ints.values())
    for l in sorted(locs, key=lambda x: steps[x] - ints[x], reverse=True)[: max(rest, 0)]:
        ints[l] += 1
    return {l: max(1, v) for l, v in ints.items()}


FAMILY = {"en-US": "germanic", "de-DE": "germanic", "nl-NL": "germanic", "sv-SE": "germanic", "da-DK": "germanic",
          "nb-NO": "germanic", "is-IS": "germanic", "af-ZA": "germanic", "cy-GB": "celtic", "fr-FR": "italic",
          "es-ES": "italic", "it-IT": "italic", "pt-PT": "italic", "ro-RO": "italic", "zh-CN": "sino-tibetan",
          "zh-TW": "sino-tibetan", "my-MM": "sino-tibetan", "th-TH": "kra-dai", "id-ID": "austronesian",
          "ms-MY": "austronesian", "jv-ID": "austronesian", "tl-PH": "austronesian", "sw-KE": "niger-congo",
          "am-ET": "afro-asiatic", "ar-SA": "afro-asiatic", "he-IL": "afro-asiatic"}


def run_personalized(out, args, model, tok, params, clients, client_locales, weights, encoded, rng, dev, test, log,
                     device, numel, started, locales, alloc_steps=None, proxy_all=None):
    """FedLFC / MuLA-F / FedSA-LoRA / Ditto / DALS-pool loop."""
    assert args.arm == "fedit", "the personalized baselines train both factors"
    init = [p.detach().clone() for p in params]
    is_a = [i % 2 == 1 for i in range(len(params))]  # params = [B_0, A_0, B_1, A_1, ...]
    if args.personalize == "fedlfc":
        groups = {FAMILY[l] for l in locales}
        state = {g: [t.clone() for t in init] for g in groups}
        group_of = {l: FAMILY[l] for l in locales}
    elif args.personalize == "fedsa":
        # FedSA-LoRA (Guo et al., ICLR 2025): A is aggregated over all clients, every client keeps its own B.
        shared_a = [t.clone() for t in init]
        own_b = {c: [t.clone() for t in init] for c in range(len(clients))}
        group_of = {l: l for l in locales}
    elif args.personalize == "ditto":
        # Ditto (Li et al., ICML 2021): global FedAvg adapter + per-client L2-anchored personalized adapter v_k.
        shared = [t.clone() for t in init]
        own_v = {c: [t.clone() for t in init] for c in range(len(clients))}
        group_of = {l: l for l in locales}
    elif args.personalize == "pool":
        shared = [t.clone() for t in init]  # global A and B
        in_res = [{"a": a_, "b": not a_, "ab": True}[args.pool_factor] for a_ in is_a]  # entries with a residual
        resid = {l: [torch.zeros_like(t) if in_res[i] else None for i, t in enumerate(init)] for l in locales}
        prev_dev, lam_trace, eb_sq = {}, [], {l: [0.0, 0.0, 0] for l in locales}  # running S, Q, pairs
        if args.pool_cross or args.pool_auto != "none":
            args.pool_eb = True
        high_anchors: set[str] = set()
        if args.pool_auto != "none" and proxy_all:
            mean_p = float(np.mean([proxy_all[l] for l in locales if l in proxy_all]))
            high_anchors = {l for l in locales if l in proxy_all and proxy_all[l] <= mean_p}
        if args.pool_auto != "none" and not high_anchors:
            high_anchors = set(locales[: max(1, len(locales) // 2)])

        @torch.no_grad()
        def val_loss(loc_: str, cv: float, inc: dict | None = None) -> float:
            """Mean token loss on the language's held-out examples of (A + cv r, B), or of (A + r + cv inc, B)."""
            for i, p in enumerate(params):
                if not in_res[i]:
                    p.copy_(shared[i])
                elif inc is None:
                    p.copy_(shared[i] + cv * resid[loc_][i])
                else:
                    p.copy_(shared[i] + resid[loc_][i] + cv * inc[i])
            was = model.training
            model.eval()
            total = count = 0.0
            rows = [encoded[j] for j in VAL_BY_LANG.get(loc_, [])]
            for m0 in range(0, len(rows), args.micro_batch):
                batch = collate(rows[m0 : m0 + args.micro_batch], tok.pad_token_id, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                labels = batch["labels"][:, 1:]
                total += float(F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                               ignore_index=-100, reduction="sum"))
                count += float((labels != -100).sum())
            model.train(was)
            return total / max(count, 1.0)
        last_e, cross_sq, client_delta = {}, {l: [0.0, 0, 0.0, 0] for l in locales}, {}  # per client; S, pairs, Q, n
        n_cl = len(clients)
        horizon = {l: 1.0 if args.pool_myopic else
                   (args.rounds - JOIN.get(l, 1) + 1) * (1.0 - math.comb(n_cl - client_locales.count(l), min(args.sample, n_cl))
                                  / math.comb(n_cl, min(args.sample, n_cl))) for l in locales}
        group_of = {l: l for l in locales}
    else:
        state = {l: [t.clone() for t in init] for l in locales}  # A entries are the language centers
        shared_b = [t.clone() for t in init]                     # B entries are global
        group_of = {l: l for l in locales}

    def start_of(loc: str, client: int | None = None) -> list[torch.Tensor]:
        if args.personalize == "fedlfc":
            return state[group_of[loc]]
        if args.personalize == "fedsa":
            return [shared_a[i] if is_a[i] else own_b[client][i] for i in range(len(params))]
        if args.personalize == "ditto":
            return shared if client is None else own_v[client]
        if args.personalize == "pool":
            return [shared[i] + resid[loc][i] if in_res[i] else shared[i] for i in range(len(params))]
        return [state[loc][i] if is_a[i] else shared_b[i] for i in range(len(params))]

    def evaluate_states(frame, keep_records: bool) -> dict:
        total = correct = intent = 0.0
        by_locale, records = {}, []
        for loc, g in frame.groupby("locale"):
            # FedSA / Ditto: every client of the locale is evaluated with its own adapter and the scores are averaged.
            owners = [c for c, l in enumerate(client_locales) if l == loc] if args.personalize in ("fedsa", "ditto") else [None]
            rs = []
            for c in owners:
                with torch.no_grad():
                    for p, v in zip(params, start_of(loc, c)):
                        p.copy_(v)
                rs.append(evaluate(model, tok, g.reset_index(drop=True), args.eval_batch, args.max_new_tokens,
                                   keep_records and not rs))
            r = rs[0]
            if len(rs) > 1:
                r = {"n": r["n"], "accuracy": float(np.mean([x["accuracy"] for x in rs])),
                     "intent_accuracy": float(np.mean([x["intent_accuracy"] for x in rs])),
                     "by_locale": {loc: {k: float(np.mean([x["by_locale"][loc][k] for x in rs]))
                                         for k in ("exact", "intent")} | {"n": r["by_locale"][loc]["n"]}},
                     "records": rs[0].get("records", [])}
            by_locale[loc] = r["by_locale"][loc]
            total += r["n"]
            correct += r["accuracy"] * r["n"]
            intent += r["intent_accuracy"] * r["n"]
            records.extend(r.get("records", []))
        res = {"accuracy": correct / total, "intent_accuracy": intent / total, "n": int(total), "by_locale": by_locale}
        if keep_records:
            res["records"] = records
        return res

    total_up = total_down = 0
    dev_curve, last_dev = [], None
    steps_by_locale = {l: 0 for l in locales}
    halves, visits = {}, {}
    if args.personalize == "pool" and args.pool_split:  # two fixed halves per client, alternated across participations
        for c_, ids in enumerate(clients):
            ids = np.array(ids)
            perm = np.random.default_rng(20261104 + c_).permutation(len(ids))
            halves[c_] = (ids[perm[0::2]], ids[perm[1::2]])
    model.train()
    for rnd in range(1, args.rounds + 1):
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (rnd - 1) / max(1, args.rounds - 1))))
        if JOIN:
            eligible = np.array([c for c in range(len(clients)) if JOIN.get(client_locales[c], 1) <= rnd])
            chosen = rng.choice(eligible, size=min(args.sample, len(eligible)), replace=False)
        else:
            chosen = rng.choice(len(clients), size=min(args.sample, len(clients)), replace=False)
        sums = {}
        losses = []
        for c in chosen:
            loc = client_locales[c]
            start = [t.clone() for t in (shared if args.personalize == "ditto" else start_of(loc, int(c)))]
            others = []
            if args.personalize == "mulaf" and args.mulaf_orth > 0:
                others = [[state[l][i] for i in range(len(params)) if is_a[i]] for l in locales if l != loc]
            with torch.no_grad():
                for p, v in zip(params, start):
                    p.copy_(v)
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
            n_local = args.local_steps
            if args.low_coverage_steps > 0:
                # Composes with the coverage-adaptive local computation of the main loop.
                proxy_p = {r["locale"]: r["nll_token"] * r["fertility"] for r in map(json.loads, open(args.proxies))}
                if proxy_p[loc] > float(np.mean([proxy_p[l] for l in locales])):
                    n_local = args.low_coverage_steps
            if alloc_steps:  # closed-form allocation of the main loop
                n_local = alloc_steps["by_client"][str(c)] if "by_client" in alloc_steps else alloc_steps[loc]
            steps_by_locale[loc] += n_local
            pool_ids = clients[c]
            if halves:
                pool_ids = halves[int(c)][visits.get(int(c), 0) % 2]
                visits[int(c)] = visits.get(int(c), 0) + 1
            for _ in range(n_local):
                idx = rng.choice(pool_ids, size=min(args.batch_size, len(pool_ids)), replace=False)
                n_tok = sum(sum(1 for t in encoded[i][1] if t != -100) for i in idx)
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                for m0 in range(0, len(idx), args.micro_batch):
                    batch = collate([encoded[i] for i in idx[m0 : m0 + args.micro_batch]], tok.pad_token_id, device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                           batch["labels"][:, 1:].reshape(-1), ignore_index=-100, reduction="sum") / n_tok
                    loss.backward()
                    loss_sum += float(loss.detach())
                if others:
                    a_params = [p for p, a in zip(params, is_a) if a]
                    orth = sum((a @ o[j].T).pow(2).sum() for o in others for j, a in enumerate(a_params))
                    (args.mulaf_orth * orth).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(loss_sum)
            with torch.no_grad():
                delta = [p.detach() - v for p, v in zip(params, start)]
                if args.personalize == "pool" and (args.pool_cross or args.pool_auto != "none"):
                    client_delta[int(c)] = {i: delta[i].clone() for i in range(len(params)) if in_res[i]}
            if args.personalize == "ditto":
                # Personalized step: v_k <- v_k - lr * grad(L_k(v_k) + (lambda / 2) ||v_k - w^t||^2)
                n_ditto = args.ditto_steps if args.ditto_steps > 0 else n_local
                steps_by_locale[loc] += n_ditto
                with torch.no_grad():
                    for p, v in zip(params, own_v[int(c)]):
                        p.copy_(v)
                d_opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
                for _ in range(n_ditto):
                    idx = rng.choice(pool_ids, size=min(args.batch_size, len(pool_ids)), replace=False)
                    n_tok = sum(sum(1 for t in encoded[i][1] if t != -100) for i in idx)
                    d_opt.zero_grad(set_to_none=True)
                    for m0 in range(0, len(idx), args.micro_batch):
                        batch = collate([encoded[i] for i in idx[m0 : m0 + args.micro_batch]], tok.pad_token_id, device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                               batch["labels"][:, 1:].reshape(-1), ignore_index=-100, reduction="sum") / n_tok
                        loss.backward()
                    if args.ditto_lambda > 0:
                        reg = 0.5 * args.ditto_lambda * sum(((p - g) ** 2).sum() for p, g in zip(params, start))
                        reg.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    d_opt.step()
                with torch.no_grad():
                    for v, p in zip(own_v[int(c)], params):
                        v.copy_(p.detach())
            w = float(weights[c])
            key_all = "__all__"
            if args.personalize == "fedsa":
                with torch.no_grad():
                    for i, p in enumerate(params):
                        if not is_a[i]:
                            own_b[int(c)][i].copy_(p.detach())  # B stays on the client
            keys = {group_of[loc], key_all} if args.personalize in ("mulaf", "pool") else {group_of[loc]}
            for key in ({key_all} if args.personalize in ("fedsa", "ditto") else keys):
                acc = sums.setdefault(key, [0.0, [torch.zeros_like(t) for t in delta]])
                acc[0] += w
                for a_, d_ in zip(acc[1], delta):
                    a_.add_(w * d_)
            total_up += 2 * numel
        with torch.no_grad():
            if args.personalize == "pool":
                wsum_all, acc_all = sums.pop(key_all)
                ubar = [d_ / wsum_all for d_ in acc_all]
                for t, u in zip(shared, ubar):
                    t.add_(u)
                lam_round, gate_round = {}, {}
                if args.pool_cross or args.pool_auto != "none":  # signal from pairs of different clients of the same language
                    for c_, dl in client_delta.items():
                        loc_ = client_locales[c_]
                        e_ = {i: dl[i] - ubar[i] for i in dl}
                        st_ = cross_sq[loc_]
                        st_[2] += sum(float(v.pow(2).sum()) for v in e_.values())
                        st_[3] += 1
                        for c2, e2 in last_e.items():
                            if c2 != c_ and client_locales[c2] == loc_:
                                st_[0] += sum(float((e_[i] * e2[i]).sum()) for i in e_)
                                st_[1] += 1
                        last_e[c_] = e_
                    client_delta.clear()
                # Precompute consecutive updates for all sampled languages before applying auto-guard
                devs_round = {key: {i: acc[i] / wsum - ubar[i] for i in range(len(params)) if in_res[i]}
                              for key, (wsum, acc) in sums.items()}
                if args.pool_eb and not args.pool_cross:
                    for key, dev_ in devs_round.items():
                        prev = prev_dev.get(key)
                        if prev is not None:
                            acc_ = eb_sq[key]
                            acc_[0] += sum(float((dev_[i] * prev[i]).sum()) for i in dev_)
                            acc_[1] += 0.5 * sum(float(dev_[i].pow(2).sum() + prev[i].pow(2).sum()) for i in dev_)
                            acc_[2] += 1
                        prev_dev[key] = dev_

                def _snr_seq(l_: str) -> float | None:
                    a_ = eb_sq[l_]
                    if not a_[2]:
                        return None
                    sig = max(0.0, a_[0] / a_[2])
                    return sig / max(a_[1] / a_[2] - sig, 1e-30)

                def _snr_cross(l_: str) -> float | None:
                    s_ = cross_sq[l_]
                    if not s_[1]:
                        return None
                    sig = max(0.0, s_[0] / s_[1])
                    return sig / max(s_[2] / s_[3] - sig, 1e-30)

                auto_mem_floor = 0.0
                auto_use_cross = False
                if args.pool_auto == "excess":
                    diffs = []
                    for h_ in high_anchors:
                        rs = _snr_seq(h_)
                        if rs is not None:
                            rc = _snr_cross(h_) or 0.0
                            diffs.append(max(0.0, rs - rc))
                    if diffs:
                        auto_mem_floor = float(np.mean(diffs))
                elif args.pool_auto == "switch":
                    h_lams = []
                    for h_ in high_anchors:
                        rs = _snr_seq(h_)
                        if rs is not None:
                            h_lams.append(1.0 / (1.0 + horizon[h_] * rs))
                    if h_lams and float(np.mean(h_lams)) < 0.5:
                        auto_use_cross = True

                for key, dev_ in devs_round.items():
                    lam = args.pool_lambda
                    if args.pool_cross:
                        rc = _snr_cross(key)
                        lam = 1.0 if rc is None else 1.0 / (1.0 + horizon[key] * rc)
                    elif args.pool_auto == "excess":
                        rs = _snr_seq(key)
                        rc = _snr_cross(key) or 0.0
                        if rs is None:
                            lam = 1.0
                        else:
                            snr_g = max(rc, rs - auto_mem_floor)
                            lam = 1.0 / (1.0 + horizon[key] * snr_g)
                    elif args.pool_auto == "switch":
                        snr_g = _snr_cross(key) if auto_use_cross else _snr_seq(key)
                        lam = 1.0 if snr_g is None else 1.0 / (1.0 + horizon[key] * snr_g)
                    elif args.pool_eb:
                        rs = _snr_seq(key)
                        lam = 1.0 if rs is None else 1.0 / (1.0 + horizon[key] * rs)
                    gate = 1.0
                    if args.pool_gate and args.pool_val > 0 and lam < 1.0:
                        inc = {i: (1.0 - lam) * d_ for i, d_ in dev_.items()}
                        ls_ = [val_loss(key, cv, inc) for cv in (0.0, 0.5, 1.0)]
                        a2 = 2.0 * (ls_[2] - 2.0 * ls_[1] + ls_[0])
                        a1 = -3.0 * ls_[0] + 4.0 * ls_[1] - ls_[2]
                        gate = min(1.0, max(0.0, -a1 / (2.0 * a2))) if a2 > 0 else (1.0 if ls_[2] <= ls_[0] else 0.0)
                        gate_round[key] = round(gate, 4)
                    for i, d_ in dev_.items():
                        resid[key][i].add_(gate * (1.0 - lam) * d_)
                    lam_round[key] = round(lam, 4)
                cal_round = {}
                if args.pool_val > 0 and not args.pool_gate:  # rescale each residual to its held-out optimum along its line
                    for key in lam_round:
                        if all(float(resid[key][i].abs().max()) == 0.0 for i in range(len(params)) if in_res[i]):
                            continue
                        ls_ = [val_loss(key, cv) for cv in (0.0, 0.5, 1.0)]
                        a2 = 2.0 * (ls_[2] - 2.0 * ls_[1] + ls_[0])   # L(c) = a2 c^2 + a1 c + a0 through the three points
                        a1 = -3.0 * ls_[0] + 4.0 * ls_[1] - ls_[2]
                        cstar = min(1.0, max(0.0, -a1 / (2.0 * a2))) if a2 > 0 else (1.0 if ls_[2] <= ls_[0] else 0.0)
                        for i in range(len(params)):
                            if in_res[i]:
                                resid[key][i].mul_(cstar)
                        cal_round[key] = round(cstar, 4)
                lam_trace.append({"round": rnd, "lambda": lam_round} | ({"scale": cal_round} if cal_round else {})
                                 | ({"gate": gate_round} if gate_round else {})
                                 | ({"auto_mem_floor": round(auto_mem_floor, 5)} if args.pool_auto == "excess" else {})
                                 | ({"auto_use_cross": auto_use_cross} if args.pool_auto == "switch" else {}))
                sums = {}
            for key, (wsum, acc) in sums.items():
                if args.personalize == "fedlfc":
                    for t, d_ in zip(state[key], acc):
                        t.add_(d_ / wsum)
                elif args.personalize == "fedsa":
                    for i, (t, d_) in enumerate(zip(shared_a, acc)):
                        if is_a[i]:
                            t.add_(d_ / wsum)
                elif args.personalize == "ditto":
                    for t, d_ in zip(shared, acc):
                        t.add_(d_ / wsum)
                elif key == "__all__":
                    for i, (t, d_) in enumerate(zip(shared_b, acc)):
                        if not is_a[i]:
                            t.add_(d_ / wsum)
                else:
                    for i, (t, d_) in enumerate(zip(state[key], acc)):
                        if is_a[i]:
                            t.add_(d_ / wsum)
        total_down += 2 * numel * len(chosen)
        log.write(json.dumps({"round": rnd, "loss": float(np.mean(losses)), "lr": lr, "up_bytes": total_up,
                              "down_bytes": total_down}
                             | ({"pool_lambda": lam_trace[-1]["lambda"]} if args.personalize == "pool" else {})) + "\n")
        log.flush()
        if rnd % args.eval_every == 0 or rnd == args.rounds:
            d = last_dev = evaluate_states(dev, keep_records=False)
            dev_curve.append({"round": rnd, "accuracy": d["accuracy"], "intent_accuracy": d["intent_accuracy"],
                              "by_locale": {k: v["exact"] for k, v in d["by_locale"].items()}, "up_bytes": total_up})
            log.write(json.dumps({"round": rnd, "dev_accuracy": d["accuracy"], "dev_intent": d["intent_accuracy"]}) + "\n")
            log.flush()
            model.train()
    result = {"arm": args.arm, "personalize": args.personalize, "lr": args.lr, "rounds": args.rounds,
              "dev_curve": dev_curve, "dev": last_dev, "up_bytes": total_up, "down_bytes": total_down,
              "local_steps_by_locale": steps_by_locale, "local_steps_total": int(sum(steps_by_locale.values())),
              "test": evaluate_states(test, keep_records=True)}
    if args.personalize == "pool" and args.pool_eval_shared:  # every language with its residual removed
        saved_resid = resid
        resid = {l: [None if t is None else torch.zeros_like(t) for t in r] for l, r in saved_resid.items()}
        result["test_shared"] = evaluate_states(test, keep_records=True)
        resid = saved_resid
    if args.personalize == "pool" and args.pool_eval_swap > 0:  # language ell evaluated with language k's residual
        saved_resid = resid
        sub = test.groupby("locale", group_keys=False).head(args.pool_eval_swap).reset_index(drop=True)
        matrix = {l: {} for l in locales}
        for j in range(len(locales)):
            resid = {locales[i]: saved_resid[locales[(i + j) % len(locales)]] for i in range(len(locales))}
            ev = evaluate_states(sub, keep_records=False)
            for i, l in enumerate(locales):
                matrix[l][locales[(i + j) % len(locales)]] = ev["by_locale"][l]["exact"]
        resid = {l: [None if t is None else torch.zeros_like(t) for t in r] for l, r in saved_resid.items()}
        ev = evaluate_states(sub, keep_records=False)
        result["swap"] = {"n": args.pool_eval_swap, "matrix": matrix,
                          "none": {l: ev["by_locale"][l]["exact"] for l in locales}}
        resid = saved_resid
    if args.personalize == "pool" and args.pool_eval_route and PROBE_TEXT:
        from collections import Counter

        def grams(text: str) -> Counter:
            t = " " + " ".join(str(text).lower().split()) + " "
            return Counter(t[i:i + n] for n in (1, 2, 3) for i in range(len(t) - n + 1))
        counts = {l: sum((grams(x) for x in PROBE_TEXT[l]), Counter()) for l in locales}
        vocab = set().union(*counts.values())
        totals = {l: sum(c.values()) + len(vocab) for l, c in counts.items()}

        def identify(text: str) -> str:  # multinomial naive Bayes, add-one smoothing, uniform prior
            g = grams(text)
            return max(locales, key=lambda l: sum(k * math.log((counts[l].get(x, 0) + 1) / totals[l])
                                                    for x, k in g.items()))
        routed = test.assign(route=[identify(u) for u in test.utt])
        per = {l: [0.0, 0.0] for l in locales}  # exact * n, n
        for p_, g_ in routed.groupby("route"):
            with torch.no_grad():
                for p, v in zip(params, start_of(p_)):
                    p.copy_(v)
            ev = evaluate(model, tok, g_.drop(columns="route").reset_index(drop=True), args.eval_batch,
                          args.max_new_tokens, False)
            for l, v in ev["by_locale"].items():
                per[l][0] += v["exact"] * v["n"]
                per[l][1] += v["n"]
        result["route"] = {"lid_accuracy": {l: float((g_.route == l).mean()) for l, g_ in routed.groupby("locale")},
                           "exact": {l: v[0] / v[1] for l, v in per.items() if v[1]},
                           "confusion": {l: g_.route.value_counts().to_dict() for l, g_ in routed.groupby("locale")}}
    if args.personalize == "pool" and args.save_adapters and MODULE_KEYS:
        # adapters_shared.pt (A, B) and adapters_<locale>.pt (A + r, B), in the format of adapters.pt
        def pack(entries):
            return {key: {"a": entries[2 * j + 1].detach().cpu(), "b": entries[2 * j].detach().cpu(), "scale": sc}
                    for j, (key, sc) in enumerate(MODULE_KEYS)}
        torch.save(pack(shared), out / "adapters_shared.pt")
        for l in locales:
            torch.save(pack([shared[i] + resid[l][i] if in_res[i] else shared[i] for i in range(len(params))]),
                       out / f"adapters_{l}.pt")
    if args.personalize == "pool":
        result["pool_lambda_trace"] = lam_trace
        result["pool_horizon"] = horizon
        result["pool_snr"] = {l: (max(0.0, v[0] / v[2]) / max(v[1] / v[2] - max(0.0, v[0] / v[2]), 1e-30) if v[2] else None)
                              for l, v in eb_sq.items()}
        if args.pool_cross:
            result["pool_snr"] = {l: (max(0.0, v[0] / v[1]) / max(v[2] / v[3] - max(0.0, v[0] / v[1]), 1e-30) if v[1] else None)
                                  for l, v in cross_sq.items()}
        elif args.pool_auto != "none":
            result["pool_snr_cross"] = {l: (max(0.0, v[0] / v[1]) / max(v[2] / v[3] - max(0.0, v[0] / v[1]), 1e-30) if v[1] else None)
                                        for l, v in cross_sq.items()}
            result["pool_auto"] = args.pool_auto
        result["resid_norm"] = {l: float(sum(t.pow(2).sum() for t in r if t is not None) ** 0.5) for l, r in resid.items()}
    result["seconds"] = time.time() - started
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "status.json").write_text(json.dumps({"status": "COMPLETE", "dev": result["dev"]["accuracy"],
                                                 "test": result["test"]["accuracy"], "seconds": result["seconds"]}))
    print(json.dumps({"personalize": args.personalize, "dev": result["dev"]["accuracy"], "test": result["test"]["accuracy"]}))


if __name__ == "__main__":
    main()
