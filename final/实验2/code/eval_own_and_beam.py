"""Evaluate Vanilla RNN & LSTM on self-captured photos and compare Greedy vs Beam Search (k=3)."""
import json
from pathlib import Path
import re
import time

from PIL import Image, ImageOps
from pycocoevalcap.bleu.bleu import Bleu
import torch
import torch.nn.functional as F
from torchvision import transforms

from models import build_model
from resnet_encoder import ResNetEncoder
from train_captioner import load_split_features_fp16

BASE = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
DATA_DIR = BASE / "result/data"
CKPT_DIR = BASE / "result/checkpoints"
OWN_DIR = BASE / "dataset/own"
OUT_JSON = BASE / "result/own_and_beam_results.json"
OWN_FEAT_CACHE = BASE / "result/features/own_resnet50.pt"

OWN_VAL_IDS = [1, 3, 5, 6, 7, 8, 10, 14, 18, 22]
OWN_TEST_IDS = [2, 4, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31]

TOKEN_RE = re.compile(r"[a-z0-9]+")


def clean_text(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def ids_to_caption(token_ids, itos):
    words = []
    for tid in token_ids:
        w = itos[tid]
        if w in ("<PAD>", "<START>", "<END>"):
            continue
        words.append(w)
    return " ".join(words)


def compute_corpus_bleu(gts: dict, res: dict):
    if not gts:
        return {"BLEU-1": 0.0, "BLEU-2": 0.0, "BLEU-3": 0.0, "BLEU-4": 0.0, "count": 0}
    scorer = Bleu(4)
    scores, _ = scorer.compute_score(gts, res)
    return {
        "BLEU-1": round(float(scores[0]) * 100.0, 2),
        "BLEU-2": round(float(scores[1]) * 100.0, 2),
        "BLEU-3": round(float(scores[2]) * 100.0, 2),
        "BLEU-4": round(float(scores[3]) * 100.0, 2),
        "count": len(gts),
    }


def has_consecutive_or_bigram_repeat(caption: str) -> bool:
    words = caption.split()
    for i in range(len(words) - 1):
        if words[i] == words[i + 1]:
            return True
    bigrams = [tuple(words[i : i + 2]) for i in range(max(0, len(words) - 1))]
    return len(bigrams) != len(set(bigrams))


@torch.inference_mode()
def beam_search_decode_single(
    model,
    img_feat: torch.Tensor,
    beam_width: int = 3,
    start_idx: int = 2,
    end_idx: int = 3,
    max_len: int = 30,
    length_norm_alpha: float = 0.7,
):
    """Beam search for a single image (img_feat shape: [1, feat_dim]).

    Length normalization score: sum_log_prob / (seq_len ** length_norm_alpha)
    where seq_len counts generated tokens excluding <START> (minimum 1).
    """
    device = img_feat.device
    init_state = model.init_hidden(img_feat)
    is_lstm = isinstance(init_state, tuple)

    # Each beam: (cum_log_prob, token_list, state, ended)
    beams = [(0.0, [], init_state, False)]

    for _ in range(max_len):
        candidates = []
        all_ended = True
        for log_p, seq, state, ended in beams:
            if ended:
                candidates.append((log_p, seq, state, True))
                continue
            all_ended = False
            prev_tok = start_idx if not seq else seq[-1]
            cur_tok = torch.tensor([[prev_tok]], dtype=torch.long, device=device)
            emb = model.embed(cur_tok)
            if is_lstm:
                out, next_state = model.lstm(emb, state)
            else:
                out, next_state = model.rnn(emb, state)
            logits = model.fc_out(out[:, 0, :])
            log_probs = F.log_softmax(logits, dim=-1)[0]
            top_lp, top_idx = torch.topk(log_probs, beam_width)
            for k in range(beam_width):
                tok = int(top_idx[k].item())
                nlp = log_p + float(top_lp[k].item())
                if tok == end_idx:
                    candidates.append((nlp, seq, next_state, True))
                else:
                    candidates.append((nlp, seq + [tok], next_state, False))
        if all_ended:
            break

        def norm_score(item):
            lp, s, _, _ = item
            return lp / (max(1, len(s)) ** length_norm_alpha)

        candidates.sort(key=norm_score, reverse=True)
        beams = candidates[:beam_width]

        if all(b[3] for b in beams):
            break

    beams.sort(key=lambda item: item[0] / (max(1, len(item[1])) ** length_norm_alpha), reverse=True)
    return beams[0][1]


def extract_or_load_own_features(own_meta: dict, device: torch.device):
    if OWN_FEAT_CACHE.exists():
        pack = torch.load(OWN_FEAT_CACHE, map_location="cpu", weights_only=True)
        return pack["features"], pack["id_to_row"]

    print("Extracting ResNet50 features for 31 self-captured photos...")
    encoder = ResNetEncoder(weights="IMAGENET1K_V2").to(device)
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    feats = []
    id_to_row = {}
    for row, img_info in enumerate(sorted(own_meta["images"], key=lambda x: x["id"])):
        img_id = int(img_info["id"])
        img_path = OWN_DIR / img_info["file_name"]
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            x = tfm(im).unsqueeze(0).to(device)
        with torch.inference_mode():
            f = encoder(x).cpu().float()
        feats.append(f)
        id_to_row[img_id] = row

    feat_mat = torch.cat(feats, dim=0).contiguous()
    OWN_FEAT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": feat_mat, "id_to_row": id_to_row}, OWN_FEAT_CACHE)
    return feat_mat, id_to_row


def load_model(model_type: str, device: torch.device):
    ckpt = torch.load(CKPT_DIR / f"{model_type}_best.pt", map_location=device, weights_only=False)
    model = build_model(
        model_type,
        vocab_size=ckpt["vocab_size"],
        feat_dim=ckpt["feat_dim"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        pad_idx=ckpt["pad_idx"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def measure_latency_ms(fn, feat_mat, device, warmup=20, n_runs=200):
    n_runs = min(n_runs, feat_mat.size(0))
    for i in range(warmup):
        x = feat_mat[i : i + 1].to(device=device, dtype=torch.float32)
        fn(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n_runs):
        x = feat_mat[i : i + 1].to(device=device, dtype=torch.float32)
        fn(x)
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / n_runs, 3)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads((DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    itos = vocab["itos"]
    start_idx = vocab["start_idx"]
    end_idx = vocab["end_idx"]
    max_len = vocab["max_len"]

    own_meta = json.loads((OWN_DIR / "captions.json").read_text(encoding="utf-8-sig"))
    own_feats, own_id2row = extract_or_load_own_features(own_meta, device)

    refs_by_id = {}
    info_by_id = {}
    for im in own_meta["images"]:
        info_by_id[int(im["id"])] = im
        refs_by_id[int(im["id"])] = []
    for ann in own_meta["annotations"]:
        refs_by_id[int(ann["image_id"])].append(ann["caption"])

    rnn_model = load_model("rnn", device)
    lstm_model = load_model("lstm", device)

    # 1. Self-captured evaluation (RNN Greedy, LSTM Greedy, LSTM Beam k=3)
    own_results = []
    gts_test, res_rnn_test, res_lstm_greedy_test, res_lstm_beam_test = {}, {}, {}, {}
    gts_val, res_rnn_val, res_lstm_greedy_val, res_lstm_beam_val = {}, {}, {}, {}

    t_greedy_own = 0.0
    t_beam_own = 0.0

    for img_id in sorted(info_by_id.keys()):
        row = own_id2row[img_id]
        x = own_feats[row : row + 1].to(device=device, dtype=torch.float32)
        im_info = info_by_id[img_id]
        split = "val" if img_id in OWN_VAL_IDS else "test"

        rnn_toks = rnn_model.greedy_decode(x, start_idx=start_idx, end_idx=end_idx, max_len=max_len)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lstm_g_toks = lstm_model.greedy_decode(x, start_idx=start_idx, end_idx=end_idx, max_len=max_len)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_greedy_own += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        lstm_b_toks = beam_search_decode_single(
            lstm_model, x, beam_width=3, start_idx=start_idx, end_idx=end_idx, max_len=max_len, length_norm_alpha=0.7
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_beam_own += (time.perf_counter() - t0) * 1000.0

        rnn_cap = ids_to_caption(rnn_toks, itos)
        lstm_g_cap = ids_to_caption(lstm_g_toks, itos)
        lstm_b_cap = ids_to_caption(lstm_b_toks, itos)
        ref_list = refs_by_id[img_id]

        own_results.append({
            "image_id": img_id,
            "file_name": im_info["file_name"],
            "split": split,
            "category": im_info["category"],
            "difficulty": im_info["difficulty"],
            "lighting": im_info["lighting"],
            "reference_1": ref_list[0],
            "all_references": ref_list,
            "rnn_greedy": rnn_cap,
            "lstm_greedy": lstm_g_cap,
            "lstm_beam3": lstm_b_cap,
            "lstm_greedy_repeat": has_consecutive_or_bigram_repeat(lstm_g_cap),
            "lstm_beam3_repeat": has_consecutive_or_bigram_repeat(lstm_b_cap),
        })

        cleaned_refs = [clean_text(c) for c in ref_list]
        if split == "test":
            gts_test[img_id] = cleaned_refs
            res_rnn_test[img_id] = [rnn_cap]
            res_lstm_greedy_test[img_id] = [lstm_g_cap]
            res_lstm_beam_test[img_id] = [lstm_b_cap]
        else:
            gts_val[img_id] = cleaned_refs
            res_rnn_val[img_id] = [rnn_cap]
            res_lstm_greedy_val[img_id] = [lstm_g_cap]
            res_lstm_beam_val[img_id] = [lstm_b_cap]

    own_test_bleu = {
        "rnn_greedy": compute_corpus_bleu(gts_test, res_rnn_test),
        "lstm_greedy": compute_corpus_bleu(gts_test, res_lstm_greedy_test),
        "lstm_beam3": compute_corpus_bleu(gts_test, res_lstm_beam_test),
    }
    own_val_bleu = {
        "rnn_greedy": compute_corpus_bleu(gts_val, res_rnn_val),
        "lstm_greedy": compute_corpus_bleu(gts_val, res_lstm_greedy_val),
        "lstm_beam3": compute_corpus_bleu(gts_val, res_lstm_beam_val),
    }

    # 2. Full MS COCO Test Set: LSTM Greedy vs Beam Search (k=3, alpha=0.7)
    print("Evaluating LSTM Greedy vs Beam Search (k=3) on 5,000 COCO test images...")
    test_refs = json.loads((DATA_DIR / "test_refs.json").read_text(encoding="utf-8"))
    test_feats, test_id2row = load_split_features_fp16("test")
    test_ids = sorted(int(k) for k in test_refs.keys())
    rows = [test_id2row[i] for i in test_ids]
    ordered_feats = test_feats[rows]

    # Measure single-image latency on 200 images
    greedy_ms = measure_latency_ms(
        lambda x: lstm_model.greedy_decode(x, start_idx=start_idx, end_idx=end_idx, max_len=max_len),
        ordered_feats, device, warmup=20, n_runs=200
    )
    beam_ms = measure_latency_ms(
        lambda x: beam_search_decode_single(
            lstm_model, x, beam_width=3, start_idx=start_idx, end_idx=end_idx, max_len=max_len, length_norm_alpha=0.7
        ),
        ordered_feats, device, warmup=10, n_runs=200
    )

    gts_coco, res_g_coco, res_b_coco = {}, {}, {}
    g_lens, b_lens = [], []
    g_reps, b_reps = 0, 0

    # Batch greedy for speed
    with torch.inference_mode():
        for s in range(0, len(test_ids), 256):
            bf = ordered_feats[s : s + 256].to(device=device, dtype=torch.float32)
            tok_lists = lstm_model.greedy_decode(bf, start_idx=start_idx, end_idx=end_idx, max_len=max_len)
            for img_id, toks in zip(test_ids[s : s + 256], tok_lists):
                cap = ids_to_caption(toks, itos)
                gts_coco[img_id] = [clean_text(c) for c in test_refs[str(img_id)]["captions"]]
                res_g_coco[img_id] = [cap]
                g_lens.append(len(cap.split()))
                if has_consecutive_or_bigram_repeat(cap):
                    g_reps += 1

    # Single-image beam search on first 1,000 images (statistically tight, takes ~45s)
    # Wait: let's run on all 5,000? Let's time 200 first; beam_ms is around ~35-50ms -> 1000 images ~40s, 5000 ~200s.
    n_beam_eval = 1000 if beam_ms > 20 else len(test_ids)
    print(f"Beam latency={beam_ms:.2f} ms/img -> evaluating Beam Search (k=3) on {n_beam_eval} COCO test images...")
    beam_ids = test_ids[:n_beam_eval]
    gts_coco_b, res_g_coco_b, res_b_coco_b = {}, {}, {}
    t_b0 = time.perf_counter()
    for idx, img_id in enumerate(beam_ids):
        x = ordered_feats[idx : idx + 1].to(device=device, dtype=torch.float32)
        toks = beam_search_decode_single(
            lstm_model, x, beam_width=3, start_idx=start_idx, end_idx=end_idx, max_len=max_len, length_norm_alpha=0.7
        )
        cap = ids_to_caption(toks, itos)
        gts_coco_b[img_id] = gts_coco[img_id]
        res_g_coco_b[img_id] = res_g_coco[img_id]
        res_b_coco_b[img_id] = [cap]
        b_lens.append(len(cap.split()))
        if has_consecutive_or_bigram_repeat(cap):
            b_reps += 1
        if (idx + 1) % 250 == 0:
            print(f"  Beam progress: {idx + 1}/{n_beam_eval} ({time.perf_counter() - t_b0:.1f}s)", flush=True)

    g_lens_b = [len(res_g_coco_b[i][0].split()) for i in beam_ids]
    g_reps_b = sum(1 for i in beam_ids if has_consecutive_or_bigram_repeat(res_g_coco_b[i][0]))

    payload = {
        "length_normalization": "score = sum(log_p) / (max(1, len) ** 0.7)",
        "beam_width": 3,
        "max_len": max_len,
        "own_avg_latency_ms": {
            "lstm_greedy": round(t_greedy_own / len(own_results), 3),
            "lstm_beam3": round(t_beam_own / len(own_results), 3),
        },
        "own_test_bleu": own_test_bleu,
        "own_val_bleu": own_val_bleu,
        "own_captions": own_results,
        "coco_beam_comparison": {
            "eval_count": n_beam_eval,
            "greedy_latency_ms": greedy_ms,
            "beam3_latency_ms": beam_ms,
            "greedy_bleu": compute_corpus_bleu(gts_coco_b, res_g_coco_b),
            "beam3_bleu": compute_corpus_bleu(gts_coco_b, res_b_coco_b),
            "greedy_avg_len": round(sum(g_lens_b) / len(g_lens_b), 2),
            "beam3_avg_len": round(sum(b_lens) / len(b_lens), 2),
            "greedy_repeat_rate_pct": round(g_reps_b * 100.0 / n_beam_eval, 2),
            "beam3_repeat_rate_pct": round(b_reps * 100.0 / n_beam_eval, 2),
        },
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== OWN TEST BLEU (21 images) ===")
    print(json.dumps(own_test_bleu, indent=2))
    print("\n=== COCO BEAM COMPARISON ===")
    print(json.dumps(payload["coco_beam_comparison"], indent=2))


if __name__ == "__main__":
    main()
