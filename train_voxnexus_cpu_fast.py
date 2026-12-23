import os, sys, json, time, random, math, argparse, re, gc
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
import numpy as np
import torch
torch.set_num_threads(4)
try: torch.set_num_interop_threads(1)
except Exception: pass
torch.backends.mkldnn.enabled = True
torch.set_float32_matmul_precision("high")
from huggingface_hub import snapshot_download, login
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from datasets import load_dataset
import sacrebleu
from sentence_transformers import SentenceTransformer, util

REPO = "voxnexusai/VoxNexus-MT-0.6B"
BASE_DIR = "./base_model"
OUT = "./output"
CKPT_DIR = "./checkpoint"
os.makedirs(OUT, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
MAX_SRC, MAX_TGT, MAX_EVAL_TGT = 256, 128, 128
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
LEADERBOARD_2026 = "yukobayashi500/vntl-leaderboard-2026"
VNTL_DATASET = "lmg-anon/VNTL-v3.1-1k"
SPEAKER_RE = re.compile(r'^\s*(?:\[([^\]]{1,30})\][:：]\s*|【([^】]{1,20})】\s*|([^「『\s:：]{1,12})(?=[「『]))(.*)$', re.S)

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def maybe_login():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        try: login(token=tok); log("HF login OK")
        except Exception as e: log(f"HF login skipped: {e}")

def load_base():
    if not os.path.exists(os.path.join(BASE_DIR, "config.json")):
        log("Downloading base model..."); snapshot_download(REPO, local_dir=BASE_DIR)
    if BASE_DIR not in sys.path: sys.path.insert(0, BASE_DIR)
    try:
        from hf_textonly import register_t5gemma2_text_only
        register_t5gemma2_text_only(); log("Registered t5gemma2 text-only")
    except Exception as e: log(f"register skipped: {e}")
    tok = AutoTokenizer.from_pretrained(BASE_DIR, trust_remote_code=True)
    for impl in ("sdpa", "eager"):
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                BASE_DIR, trust_remote_code=True,
                torch_dtype=torch.float32, attn_implementation=impl
            ).float()
            log(f"Loaded model with {impl}"); return tok, model
        except Exception as e: log(f"{impl} load failed: {e}")
    raise RuntimeError("could not load model")

def split_speaker(line):
    m = SPEAKER_RE.match(line)
    return (None, line.strip()) if not m else ((m[1] or m[2] or m[3]).strip(), m[4].strip())

def parse_vntl(text):
    meta, _, body = text.partition("<<START>>")
    gloss = {}
    for m in re.finditer(r'Name:\s*([^|(\n]+?)\s*\(([^)]+)\)', meta):
        en, ja = m[1].strip(), m[2].strip()
        if ja and en:
            gloss[ja.replace(" ", "")] = en
            if len(ja.split()) == len(en.split()) > 1:
                gloss.update(zip(ja.split(), en.split()))
    for m in re.finditer(r'Aliases:\s*([^|\n\[]+)', meta):
        for en, ja in re.findall(r'([^,(]+)\(([^)]+)\)', m[1]):
            gloss[ja.strip()] = en.strip()
    lines = []
    for ja_raw, en_raw in re.findall(r'<<JAPANESE>>\s*(.*?)\s*<<ENGLISH>>\s*(.*?)\s*(?:</s>|(?=<<JAPANESE>>)|$)', body, re.S):
        sj, ja = split_speaker(ja_raw); se, en = split_speaker(en_raw)
        ja = " ".join(ja.split()); en = " ".join(en.split())
        if ja and en: lines.append(dict(ja=ja, en=en, spk_ja=sj))
    return gloss, lines

def pick_gloss(ja, gloss, limit=8):
    hits = {k: v for k, v in gloss.items() if k and k in ja}
    return dict(sorted(hits.items(), key=lambda kv: -len(kv[0]))[:limit])

def format_src(ja, spk=None, ctx=None, gloss=None):
    if not (spk or ctx or gloss): return f"JA: {ja}"
    g = ",".join(f"{k}={v}" for k, v in (gloss or {}).items())
    c = " / ".join((ctx or [])[-5:])
    return f"SPK:{spk or ''} | CTX:{c} | G:{g} || JA:{ja}"

def build_train_examples(rows, max_examples=20000):
    best = {}
    for row in rows:
        gloss, lines = parse_vntl(row["text"]); hist = []
        for ln in lines:
            ja, en = ln["ja"], ln["en"]
            if len(ja) > 400 or len(en) > 400: continue
            gl = pick_gloss(ja, gloss)
            spk = gloss.get(ln["spk_ja"], ln["spk_ja"]) if ln["spk_ja"] else None
            src = format_src(ja, spk, hist[-5:], gl)
            key = (ja, en)
            if key not in best or len(hist) > best[key][2]:
                best[key] = (src, en, len(hist))
            hist.append(f"{spk}: {en}" if spk else en)
    pairs = [(s, t) for s, t, _ in best.values()]
    random.Random(42).shuffle(pairs)
    return pairs[:max_examples] if max_examples and len(pairs) > max_examples else pairs

def build_val_examples(rows, max_examples=128):
    ex = []
    for row in rows:
        gloss, lines = parse_vntl(row["text"])
        if not lines: continue
        hist = []
        for ln in lines[:-1]:
            spk = gloss.get(ln["spk_ja"], ln["spk_ja"]) if ln["spk_ja"] else None
            hist.append(f"{spk}: {ln['en']}" if spk else ln["en"])
        last = lines[-1]
        gl = pick_gloss(last["ja"], gloss)
        spk = gloss.get(last["spk_ja"], last["spk_ja"]) if last["spk_ja"] else None
        ex.append((format_src(last["ja"], spk, hist[-5:], gl), last["en"]))
    random.Random(123).shuffle(ex)
    return ex[:max_examples] if max_examples and len(ex) > max_examples else ex

def load_data(args):
    log("Loading VNTL-v3.1-1k train/val...")
    ds_tr = load_dataset(VNTL_DATASET, split="train")
    ds_va = load_dataset(VNTL_DATASET, split="val")
    tr = build_train_examples(ds_tr, args.max_train_examples)
    va = build_val_examples(ds_va, args.eval_size)
    log(f"train={len(tr)} val={len(va)}"); return tr, va

def encode_src(tok, text):
    tags = [t for t in (tok.convert_tokens_to_ids(x) for x in ("<src=jpn_Jpan>", "<tgt=eng_Latn>")) if t is not None and t != tok.unk_token_id]
    body = tok.encode(text, add_special_tokens=False)[-(MAX_SRC - len(tags) - 2):]
    return [tok.bos_token_id, *tags, *body, tok.eos_token_id]

def encode_tgt(tok, text): return tok.encode(text, add_special_tokens=False)[:MAX_TGT-1] + [tok.eos_token_id]

def pre_tokenize(tok, pairs):
    srcs = [encode_src(tok, s) for s, _ in pairs]
    tgts = [encode_tgt(tok, t) for _, t in pairs]
    sizes = [max(len(a), len(b)) for a, b in zip(srcs, tgts)]
    return srcs, tgts, sizes

def pad_batch(srcs, tgts, tok, idxs):
    bs = [srcs[i] for i in idxs]; bt = [tgts[i] for i in idxs]
    ms = max(map(len, bs)); mt = max(map(len, bt))
    ms = (ms + 7)//8*8; mt = (mt + 7)//8*8
    ids = torch.full((len(bs), ms), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids); labels = torch.full((len(bt), mt), -100, dtype=torch.long)
    for i, s in enumerate(bs): ids[i, :len(s)] = torch.tensor(s); mask[i, :len(s)] = 1
    for i, t in enumerate(bt): labels[i, :len(t)] = torch.tensor(t)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}

@torch.inference_mode()
def generate_batch(model, tok, srcs, max_new_tokens=128, batch_size=8):
    model.eval(); hyps = []
    for i in range(0, len(srcs), batch_size):
        ids = [encode_src(tok, s) for s in srcs[i:i+batch_size]]
        ms = max(map(len, ids)); ms = (ms+7)//8*8
        inp = torch.full((len(ids), ms), tok.pad_token_id, dtype=torch.long); mask = torch.zeros_like(inp)
        for j, s in enumerate(ids): inp[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1
        out = model.generate(input_ids=inp, attention_mask=mask, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False, use_cache=True)
        hyps.extend(t.strip() for t in tok.batch_decode(out, skip_special_tokens=True))
    return hyps

def cosine_accuracy(hyps, refs, emb):
    eh = emb.encode(hyps, convert_to_tensor=True, batch_size=32)
    er = emb.encode(refs, convert_to_tensor=True, batch_size=32)
    sims = util.pairwise_cos_sim(eh, er).diag().cpu().numpy()
    adj = np.where(sims <= 0.5, 0.0, sims)
    ci = float(1.96 * adj.std(ddof=1) / math.sqrt(len(adj))) if len(adj) > 1 else 0.0
    return float(adj.mean()), ci, sims, adj

def metrics(hyps, refs, emb):
    acc, ci, sims, _ = cosine_accuracy(hyps, refs, emb)
    chrf_s = [sacrebleu.sentence_chrf(h, [r]).score for h, r in zip(hyps, refs)]
    return {"accuracy": acc, "accuracy_ci95": ci, "chrf_mean": float(np.mean(chrf_s)),
            "chrf_corpus": sacrebleu.corpus_chrf(hyps, [refs]).score,
            "bleu": sacrebleu.corpus_bleu(hyps, [refs]).score, "n": len(refs),
            "raw_sim_mean": float(sims.mean())}

def leaderboard_rank(acc):
    try:
        ds = load_dataset(LEADERBOARD_2026, "leaderboard", split="train")
        rows = sorted([dict(r) for r in ds], key=lambda x: x["accuracy"], reverse=True)
        rank = sum(1 for r in rows if r["accuracy"] > acc) + 1
        near = [{"rank": i+1, "model": rows[i]["model"], "accuracy": rows[i]["accuracy"]} for i in range(max(0, rank-3), min(len(rows), rank+2))]
        return {"rank": rank, "total": len(rows)+1, "nearest": near, "baselines": {"Sugoi": 0.6093, "Google": 0.5395}}
    except Exception as e: log(f"Leaderboard failed: {e}"); return {"rank": None, "error": str(e)}

def save_ckpt(model, step):
    try:
        model.save_pretrained(CKPT_DIR); json.dump({"step": step}, open(f"{CKPT_DIR}/step.json", "w")); log(f"Saved ckpt step {step}")
    except Exception as e: log(f"Save failed: {e}")

def train(args):
    torch.manual_seed(42); random.seed(42)
    tok, model = load_base(); train_pairs, val_pairs = load_data(args)

    cfg_dec = getattr(model.config, "decoder", model.config)
    n_layers = getattr(cfg_dec, "num_hidden_layers", getattr(cfg_dec, "num_layers", 12))
    top_start = int(n_layers * args.train_top_fraction)
    targets = ["q_proj","k_proj","v_proj","o_proj","out_proj","gate_proj","up_proj","down_proj"]
    try:
        lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          bias="none", task_type=TaskType.SEQ_2_SEQ_LM, target_modules=targets)
        model = get_peft_model(model, lora)
    except Exception as e:
        log(f"LoRA explicit targets failed ({e}); all-linear")
        lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          bias="none", task_type=TaskType.SEQ_2_SEQ_LM, target_modules="all-linear")
        model = get_peft_model(model, lora)

    frozen = trainable = 0
    for name, p in model.named_parameters():
        if name.startswith("encoder."): p.requires_grad = False
        if "lora_" in name:
            m = re.search(r'decoder\.layers\.(\d+)', name)
            if m and int(m.group(1)) < top_start: p.requires_grad = False
        if p.requires_grad: trainable += p.numel()
        else: frozen += p.numel()
    log(f"Decoder layers={n_layers}, top_start={top_start}, frozen={frozen:,}, trainable={trainable:,}")

    try:
        import intel_extension_for_pytorch as ipex
        model = ipex.optimize(model, dtype=torch.float32, inplace=True)
        log("IPEX optimize applied")
    except Exception as e: log(f"IPEX skipped: {e}")

    step = 0
    if os.path.exists(f"{args.resume_dir}/adapter_config.json"):
        try:
            model = PeftModel.from_pretrained(model, args.resume_dir, is_trainable=True)
            if os.path.exists(f"{args.resume_dir}/step.json"):
                step = json.load(open(f"{args.resume_dir}/step.json")).get("step", 0)
            log(f"Resumed step {step}")
        except Exception as e: log(f"Resume failed: {e}")

    params = [p for p in model.parameters() if p.requires_grad]
    try:
        from deepspeed.ops.adam import DeepSpeedCPUAdam
        opt = DeepSpeedCPUAdam(params, lr=args.lr, weight_decay=args.weight_decay)
        log("Using DeepSpeedCPUAdam (SIMD optimized)")
    except Exception as e:
        log(f"DeepSpeedCPUAdam unavailable ({e}); using AdamW")
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.max_steps
    sched = get_cosine_schedule_with_warmup(opt, min(args.warmup_steps, max(1, total_steps//10)), total_steps)
    for _ in range(step): sched.step()

    try:
        model = torch.compile(model, backend="inductor", dynamic=True, mode="max-autotune", fullgraph=False)
        log("torch.compile applied (max-autotune, dynamic=True)")
    except Exception as e:
        try:
            model = torch.compile(model, backend="inductor", dynamic=True, mode="default", fullgraph=False)
            log(f"torch.compile applied (default): {e}")
        except Exception as e2: log(f"torch.compile skipped: {e2}")

    srcs, tgts, sizes = pre_tokenize(tok, train_pairs)
    start_time = time.time(); model.train(); loss_win = []; epoch = 0

    def make_token_batches(order):
        order = sorted(order, key=sizes.__getitem__)
        batches, cur, cur_tok = [], [], 0
        for idx in order:
            n = sizes[idx]
            if cur and (cur_tok + n > args.micro_tokens or len(cur) >= args.batch_size):
                batches.append(cur); cur, cur_tok = [], 0
            cur.append(idx); cur_tok += n
        if cur: batches.append(cur)
        return batches

    while step < total_steps and (time.time() - start_time) < args.time_limit_minutes*60:
        epoch += 1
        order = list(range(len(train_pairs))); random.Random(1000+epoch).shuffle(order)
        for bi in range(0, len(order), args.batch_size * args.grad_accum):
            if step >= total_steps or (time.time() - start_time) > args.time_limit_minutes*60: break
            chunk = make_token_batches(order[bi:bi + args.batch_size * args.grad_accum])
            opt.zero_grad(set_to_none=True); loss_total = 0.0
            try:
                for mb in chunk:
                    batch = pad_batch(srcs, tgts, tok, mb)
                    loss = model(**batch).loss / max(1, len(chunk))
                    loss.backward(); loss_total += loss.item()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step(); sched.step(); step += 1; loss_win.append(loss_total)
                if step % 10 == 0:
                    elapsed = time.time() - start_time
                    log(f"step {step}/{total_steps} loss {sum(loss_win[-10:])/min(len(loss_win),10):.4f} elapsed {elapsed:.0f}s {elapsed/step:.2f}s/step")
                if step % args.save_steps == 0: save_ckpt(model, step)
            except (RuntimeError, MemoryError) as e:
                log(f"Step failed ({e}); reducing micro_tokens"); opt.zero_grad(set_to_none=True); gc.collect()
                args.micro_tokens = max(512, args.micro_tokens // 2)
                if args.micro_tokens == 512: break

    save_ckpt(model, step); log(f"Training done step {step}/{total_steps}")

    if not args.skip_eval:
        log("Evaluating base vs tuned on VNTL val...")
        emb = SentenceTransformer(EMBED_MODEL, device="cpu")
        vsrc = [s for s, _ in val_pairs]; vref = [t for _, t in val_pairs]
        base_hyps = []
        try:
            with model.disable_adapter():
                base_hyps = generate_batch(model, tok, vsrc, MAX_EVAL_TGT, args.gen_batch_size)
        except Exception as e: log(f"Base eval failed: {e}")
        try: model.enable_adapter()
        except Exception: pass
        ft_hyps = generate_batch(model, tok, vsrc, MAX_EVAL_TGT, args.gen_batch_size)
        bm = metrics(base_hyps, vref, emb) if base_hyps else {}
        fm = metrics(ft_hyps, vref, emb)
        res = {"base": bm, "finetuned": fm,
               "chrf_delta": fm["chrf_mean"] - bm.get("chrf_mean", 0),
               "accuracy_delta": fm["accuracy"] - bm.get("accuracy", 0),
               "steps": step, "lora_r": args.lora_r, "lr": args.lr,
               "train_top_fraction": args.train_top_fraction, "eval_size": len(val_pairs)}
        res["leaderboard"] = leaderboard_rank(fm["accuracy"])
        json.dump(res, open(f"{OUT}/benchmark_results.json", "w"), indent=2)
        log(json.dumps(res, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit-minutes", type=float, default=290)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--micro-tokens", type=int, default=2048)
    ap.add_argument("--train-top-fraction", type=float, default=0.5)
    ap.add_argument("--max-train-examples", type=int, default=20000)
    ap.add_argument("--eval-size", type=int, default=128)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--resume-dir", default="./checkpoint")
    ap.add_argument("--skip-eval", action="store_true", default=False)
    args = ap.parse_args(); train(args)
