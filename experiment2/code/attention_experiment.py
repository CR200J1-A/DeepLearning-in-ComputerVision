"""Bonus c: Controlled comparison of LSTM without vs with Bahdanau Spatial Attention.

Uses an identical deterministic MS COCO 2017 subset (8,000 train / 1,000 val / 1,000 test images)
and frozen ResNet50 layer4 (7x7x2048) spatial features so the no-attention baseline uses the exact
spatial average (mathematically equivalent to GAP).

Outputs:
- result/attention_results.json
- result/figures/attention_training_curves.png
- result/figures/attention_overlays.png
"""
import json
from pathlib import Path
import random
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from pycocoevalcap.bleu.bleu import Bleu
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

BASE = Path(r"D:\MyProgarm\DeepLearning in ComputerVision\experiment2")
DATA_DIR = BASE / "result/data"
COCO_DIR = BASE / "dataset/coco2017"
OWN_DIR = BASE / "dataset/own"
SPATIAL_CACHE = BASE / "result/features/spatial_subset"
CKPT_DIR = BASE / "result/checkpoints"
FIG_DIR = BASE / "result/figures"
OUT_JSON = BASE / "result/attention_results.json"

OWN_TEST_IDS = [2, 4, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31]
TOKEN_RE = re.compile(r"[a-z0-9]+")

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_text(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def ids_to_tokens(token_ids, itos):
    toks = []
    for tid in token_ids:
        w = itos[tid]
        if w in ("<PAD>", "<START>", "<END>"):
            continue
        toks.append(w)
    return toks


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


class ResNet50SpatialEncoder(nn.Module):
    """Frozen ResNet50 returning [B, 49, 2048] spatial feature map from layer4."""
    def __init__(self):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        # Keep everything up to layer4 (exclude avgpool & fc)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.stem.requires_grad_(False)
        self.eval()

    @torch.inference_mode()
    def forward(self, x):
        feat = self.stem(x)  # [B, 2048, 7, 7]
        B, C, H, W = feat.shape
        return feat.view(B, C, H * W).permute(0, 2, 1).contiguous()  # [B, 49, 2048]


class PathImageDataset(Dataset):
    def __init__(self, items, tfm):
        self.items = items  # list of (img_id, Path)
        self.tfm = tfm

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_id, path = self.items[idx]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            return img_id, self.tfm(im)


def extract_or_load_spatial(name: str, items: list, encoder, tfm, device):
    SPATIAL_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = SPATIAL_CACHE / f"{name}_7x7_fp16.pt"
    if cache_file.exists():
        pack = torch.load(cache_file, map_location="cpu", weights_only=True)
        return pack["features"], pack["id_to_row"]

    print(f"Extracting 7x7 spatial features for {name} ({len(items)} images)...", flush=True)
    t0 = time.perf_counter()
    ds = PathImageDataset(items, tfm)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    all_ids = []
    chunks = []
    for batch_ids, batch_imgs in dl:
        batch_imgs = batch_imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            sp = encoder(batch_imgs)  # [B, 49, 2048]
        chunks.append(sp.half().cpu())
        all_ids.extend(int(i) for i in batch_ids.tolist())

    feats = torch.cat(chunks, dim=0).contiguous()
    id_to_row = {img_id: row for row, img_id in enumerate(all_ids)}
    torch.save({"features": feats, "id_to_row": id_to_row}, cache_file)
    print(f"  Saved {cache_file.name}: shape={tuple(feats.shape)} in {time.perf_counter() - t0:.1f}s", flush=True)
    return feats, id_to_row


class NoAttnLSTM(nn.Module):
    """Baseline LSTM using mean-pooled spatial features (identical to GAP)."""
    def __init__(self, vocab_size, feat_dim=2048, embed_dim=256, hidden_dim=512, pad_idx=0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.img_to_h0 = nn.Linear(feat_dim, hidden_dim)
        self.img_to_c0 = nn.Linear(feat_dim, hidden_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, gap_feats):
        h0 = torch.tanh(self.img_to_h0(gap_feats)).unsqueeze(0)
        c0 = torch.tanh(self.img_to_c0(gap_feats)).unsqueeze(0)
        return (h0, c0)

    def forward(self, spatial_feats, input_ids):
        gap = spatial_feats.mean(dim=1)
        state = self.init_hidden(gap)
        emb = self.embed(input_ids)
        out, _ = self.lstm(emb, state)
        return self.fc_out(out)

    @torch.inference_mode()
    def greedy_decode(self, spatial_feats, start_idx=2, end_idx=3, max_len=30):
        B = spatial_feats.size(0)
        device = spatial_feats.device
        gap = spatial_feats.mean(dim=1)
        state = self.init_hidden(gap)
        cur = torch.full((B, 1), start_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        outputs = [[] for _ in range(B)]
        for _ in range(max_len):
            emb = self.embed(cur)
            out, state = self.lstm(emb, state)
            nxt = self.fc_out(out[:, 0, :]).argmax(dim=-1)
            for i, tok in enumerate(nxt.tolist()):
                if not finished[i]:
                    if tok == end_idx:
                        finished[i] = True
                    else:
                        outputs[i].append(tok)
            if finished.all():
                break
            cur = nxt.unsqueeze(1)
        return outputs


class BahdanauAttention(nn.Module):
    def __init__(self, feat_dim=2048, hidden_dim=512, attn_dim=256):
        super().__init__()
        self.enc_proj = nn.Linear(feat_dim, attn_dim)
        self.dec_proj = nn.Linear(hidden_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1)

    def forward(self, enc_proj_feats, h):
        # enc_proj_feats: [B, 49, attn_dim], h: [B, hidden_dim]
        score = self.v(torch.tanh(enc_proj_feats + self.dec_proj(h).unsqueeze(1))).squeeze(-1)  # [B, 49]
        alpha = F.softmax(score, dim=-1)  # [B, 49]
        return alpha


class SpatialAttnLSTM(nn.Module):
    """LSTM Decoder with Bahdanau Soft Spatial Attention over 7x7 ResNet50 feature grid."""
    def __init__(self, vocab_size, feat_dim=2048, embed_dim=256, hidden_dim=512, attn_dim=256, pad_idx=0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.img_to_h0 = nn.Linear(feat_dim, hidden_dim)
        self.img_to_c0 = nn.Linear(feat_dim, hidden_dim)
        self.attn = BahdanauAttention(feat_dim, hidden_dim, attn_dim)
        self.lstm_cell = nn.LSTMCell(embed_dim + feat_dim, hidden_dim)
        self.f_beta = nn.Linear(hidden_dim, feat_dim)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, spatial_feats):
        mean_f = spatial_feats.mean(dim=1)
        h = torch.tanh(self.img_to_h0(mean_f))
        c = torch.tanh(self.img_to_c0(mean_f))
        return h, c

    def forward(self, spatial_feats, input_ids):
        # spatial_feats: [B, 49, 2048], input_ids: [B, T]
        B, T = input_ids.shape
        h, c = self.init_hidden(spatial_feats)
        emb = self.embed(input_ids)  # [B, T, embed_dim]
        enc_proj = self.attn.enc_proj(spatial_feats)  # [B, 49, attn_dim]
        logits_steps = []
        for t in range(T):
            alpha = self.attn(enc_proj, h)  # [B, 49]
            context = (alpha.unsqueeze(-1) * spatial_feats).sum(dim=1)  # [B, 2048]
            gate = torch.sigmoid(self.f_beta(h))
            context = gate * context
            h, c = self.lstm_cell(torch.cat([emb[:, t, :], context], dim=-1), (h, c))
            logits_steps.append(self.fc_out(h))
        return torch.stack(logits_steps, dim=1)  # [B, T, vocab]

    @torch.inference_mode()
    def greedy_decode(self, spatial_feats, start_idx=2, end_idx=3, max_len=30, return_alphas=False):
        B = spatial_feats.size(0)
        device = spatial_feats.device
        h, c = self.init_hidden(spatial_feats)
        enc_proj = self.attn.enc_proj(spatial_feats)
        cur = torch.full((B,), start_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        outputs = [[] for _ in range(B)]
        alphas_out = [[] for _ in range(B)] if return_alphas else None

        for _ in range(max_len):
            alpha = self.attn(enc_proj, h)  # [B, 49]
            context = (alpha.unsqueeze(-1) * spatial_feats).sum(dim=1)
            gate = torch.sigmoid(self.f_beta(h))
            context = gate * context
            emb = self.embed(cur)
            h, c = self.lstm_cell(torch.cat([emb, context], dim=-1), (h, c))
            nxt = self.fc_out(h).argmax(dim=-1)
            alpha_cpu = alpha.cpu().numpy() if return_alphas else None
            for i, tok in enumerate(nxt.tolist()):
                if not finished[i]:
                    if tok == end_idx:
                        finished[i] = True
                    else:
                        outputs[i].append(tok)
                        if return_alphas:
                            alphas_out[i].append(alpha_cpu[i].reshape(7, 7))
            if finished.all():
                break
            cur = nxt

        if return_alphas:
            return outputs, alphas_out
        return outputs


def filter_caption_pack(split: str, id_to_row: dict):
    pack = torch.load(DATA_DIR / f"{split}_captions.pt", map_location="cpu", weights_only=True)
    img_ids = pack["image_ids"].tolist()
    seqs = pack["sequences"].to(torch.int64)
    keep_rows = []
    keep_idx = []
    for k, iid in enumerate(img_ids):
        if iid in id_to_row:
            keep_rows.append(id_to_row[iid])
            keep_idx.append(k)
    return torch.tensor(keep_rows, dtype=torch.int64), seqs[keep_idx].contiguous()


def train_and_eval_variant(
    name: str,
    model,
    tr_feats,
    tr_rows,
    tr_seqs,
    va_feats,
    va_rows,
    va_seqs,
    te_feats,
    te_id2row,
    te_refs,
    vocab,
    device,
    epochs=8,
    batch_size=128,
    lr=1e-3,
    grad_clip=5.0,
):
    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters())
    pad_idx = vocab["pad_idx"]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    print(f"\n[{name}] Training {epochs} epochs | params={param_count:,}", flush=True)
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(tr_seqs.size(0))
        tr_loss_sum, tr_tok = 0.0, 0
        for s in range(0, tr_seqs.size(0), batch_size):
            idx = perm[s : s + batch_size]
            bf = tr_feats[tr_rows[idx]].to(device=device, dtype=torch.float32, non_blocking=True)
            bs = tr_seqs[idx].to(device=device, non_blocking=True)
            inp, tgt = bs[:, :-1], bs[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(bf, inp)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            nt = int((tgt != pad_idx).sum().item())
            tr_loss_sum += float(loss.item()) * nt
            tr_tok += nt

        model.eval()
        va_loss_sum, va_tok, va_cor = 0.0, 0, 0
        with torch.inference_mode():
            for s in range(0, va_seqs.size(0), batch_size):
                bf = va_feats[va_rows[s : s + batch_size]].to(device=device, dtype=torch.float32, non_blocking=True)
                bs = va_seqs[s : s + batch_size].to(device=device, non_blocking=True)
                inp, tgt = bs[:, :-1], bs[:, 1:]
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(bf, inp)
                    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
                mask = tgt != pad_idx
                nt = int(mask.sum().item())
                va_loss_sum += float(loss.item()) * nt
                va_cor += int(((logits.argmax(dim=-1) == tgt) & mask).sum().item())
                va_tok += nt

        tr_loss = tr_loss_sum / max(1, tr_tok)
        va_loss = va_loss_sum / max(1, va_tok)
        va_acc = va_cor / max(1, va_tok)
        ep_t = time.perf_counter() - t0
        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "val_acc": round(va_acc * 100.0, 2),
            "epoch_time_sec": round(ep_t, 2),
        })
        print(
            f"  [{name}] Ep {ep:02d}/{epochs} | tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | va_acc={va_acc*100:.2f}% | {ep_t:.1f}s",
            flush=True,
        )
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, CKPT_DIR / f"{name}_subset_best.pt")

    # Measure single-image GPU latency
    with torch.inference_mode():
        for i in range(20):
            _ = model.greedy_decode(te_feats[i : i + 1].to(device, dtype=torch.float32))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_lat = 200
        for i in range(n_lat):
            _ = model.greedy_decode(te_feats[i : i + 1].to(device, dtype=torch.float32))
        torch.cuda.synchronize()
        infer_ms = round((time.perf_counter() - t0) * 1000.0 / n_lat, 3)

    # Evaluate BLEU on 1,000-image public test subset
    itos = vocab["itos"]
    te_ids = sorted(int(k) for k in te_id2row.keys())
    rows = [te_id2row[i] for i in te_ids]
    ordered = te_feats[rows]
    gts, res = {}, {}
    with torch.inference_mode():
        for s in range(0, len(te_ids), 128):
            bf = ordered[s : s + 128].to(device, dtype=torch.float32)
            out_lists = model.greedy_decode(bf, start_idx=vocab["start_idx"], end_idx=vocab["end_idx"], max_len=vocab["max_len"])
            for iid, toks in zip(te_ids[s : s + 128], out_lists):
                gts[iid] = [clean_text(c) for c in te_refs[str(iid)]["captions"]]
                res[iid] = [" ".join(ids_to_tokens(toks, itos))]

    test_bleu = compute_corpus_bleu(gts, res)
    avg_ep_time = round(sum(r["epoch_time_sec"] for r in history) / len(history), 2)
    return model, {
        "name": name,
        "param_count": param_count,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": history[best_epoch - 1]["val_acc"],
        "avg_epoch_time_sec": avg_ep_time,
        "inference_ms_per_image": infer_ms,
        "test_bleu": test_bleu,
        "history": history,
    }


def make_overlay_figure(selected_cases, out_path: Path):
    """Plot original photo + attention heatmaps for selected generated words."""
    n_rows = len(selected_cases)
    n_cols = 4  # Original + 3 attended words
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.2, 3.3 * n_rows), dpi=180)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, case in enumerate(selected_cases):
        img = Image.open(OWN_DIR / case["file_name"])
        img = ImageOps.exif_transpose(img).convert("RGB").resize((224, 224))
        img_np = np.asarray(img)

        axes[r, 0].imshow(img_np)
        axes[r, 0].set_title(f"{case['file_name']} (Original)", fontsize=9.5, fontweight="bold")
        axes[r, 0].axis("off")

        for c in range(3):
            if c < len(case["word_maps"]):
                word, attn_7x7 = case["word_maps"][c]
                attn_t = torch.tensor(attn_7x7, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                attn_up = F.interpolate(attn_t, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
                attn_up = (attn_up - attn_up.min()) / max(attn_up.max() - attn_up.min(), 1e-8)
                axes[r, c + 1].imshow(img_np)
                axes[r, c + 1].imshow(attn_up, cmap="jet", alpha=0.45)
                axes[r, c + 1].set_title(f"word: \"{word}\"", fontsize=9.5, fontweight="bold")
            axes[r, c + 1].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_attention_curves(no_attn_res, attn_res, out_path: Path):
    epochs = [r["epoch"] for r in no_attn_res["history"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=180)
    axes[0].plot(epochs, [r["val_loss"] for r in no_attn_res["history"]], marker="o", label="LSTM (No Attention)", color="#2980b9")
    axes[0].plot(epochs, [r["val_loss"] for r in attn_res["history"]], marker="s", label="LSTM + Spatial Attention", color="#e74c3c")
    axes[0].set_title("Validation Loss (8k Subset)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(frameon=False)

    metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]
    x = np.arange(len(metrics))
    w = 0.35
    v1 = [no_attn_res["test_bleu"][m] for m in metrics]
    v2 = [attn_res["test_bleu"][m] for m in metrics]
    b1 = axes[1].bar(x - w / 2, v1, w, label="LSTM (No Attention)", color="#5dade2")
    b2 = axes[1].bar(x + w / 2, v2, w, label="LSTM + Spatial Attention", color="#ec7063")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics)
    axes[1].set_ylim(0, max(max(v1), max(v2)) + 10)
    axes[1].set_title("Test Subset BLEU (%)", fontweight="bold")
    axes[1].set_ylabel("BLEU Score (%)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(frameon=False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    set_seed(42)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = json.loads((DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    split_ids = json.loads((DATA_DIR / "split_ids.json").read_text(encoding="utf-8"))
    train_refs = json.loads((DATA_DIR / "train_refs.json").read_text(encoding="utf-8"))
    val_refs = json.loads((DATA_DIR / "val_refs.json").read_text(encoding="utf-8"))
    test_refs = json.loads((DATA_DIR / "test_refs.json").read_text(encoding="utf-8"))

    rng = random.Random(42)
    sub_train_ids = sorted(rng.sample(split_ids["train_image_ids"], 8000))
    sub_val_ids = sorted(rng.sample(split_ids["val_image_ids"], 1000))
    sub_test_ids = sorted(rng.sample(split_ids["test_image_ids"], 1000))

    def to_items(ids, refs_dict):
        return [(i, COCO_DIR / refs_dict[str(i)]["file_name"]) for i in ids]

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    encoder = ResNet50SpatialEncoder().to(device)

    tr_feats, tr_id2row = extract_or_load_spatial("train_8k", to_items(sub_train_ids, train_refs), encoder, tfm, device)
    va_feats, va_id2row = extract_or_load_spatial("val_1k", to_items(sub_val_ids, val_refs), encoder, tfm, device)
    te_feats, te_id2row = extract_or_load_spatial("test_1k", to_items(sub_test_ids, test_refs), encoder, tfm, device)

    own_meta = json.loads((OWN_DIR / "captions.json").read_text(encoding="utf-8-sig"))
    own_items = [(int(im["id"]), OWN_DIR / im["file_name"]) for im in sorted(own_meta["images"], key=lambda x: x["id"])]
    own_feats, own_id2row = extract_or_load_spatial("own_31", own_items, encoder, tfm, device)
    del encoder
    torch.cuda.empty_cache()

    tr_rows, tr_seqs = filter_caption_pack("train", tr_id2row)
    va_rows, va_seqs = filter_caption_pack("val", va_id2row)
    print(f"Subset captions -> train={tr_seqs.size(0)}, val={va_seqs.size(0)}", flush=True)

    set_seed(42)
    no_attn_model = NoAttnLSTM(vocab["vocab_size"], feat_dim=2048, embed_dim=256, hidden_dim=512, pad_idx=vocab["pad_idx"])
    no_attn_model, no_attn_res = train_and_eval_variant(
        "lstm_no_attn", no_attn_model, tr_feats, tr_rows, tr_seqs, va_feats, va_rows, va_seqs,
        te_feats, te_id2row, test_refs, vocab, device, epochs=8
    )

    set_seed(42)
    attn_model = SpatialAttnLSTM(vocab["vocab_size"], feat_dim=2048, embed_dim=256, hidden_dim=512, attn_dim=256, pad_idx=vocab["pad_idx"])
    attn_model, attn_res = train_and_eval_variant(
        "lstm_spatial_attn", attn_model, tr_feats, tr_rows, tr_seqs, va_feats, va_rows, va_seqs,
        te_feats, te_id2row, test_refs, vocab, device, epochs=8
    )

    # Evaluate both on 21 self-captured test images
    own_refs_by_id = {int(im["id"]): [] for im in own_meta["images"]}
    for ann in own_meta["annotations"]:
        own_refs_by_id[int(ann["image_id"])].append(ann["caption"])

    itos = vocab["itos"]
    gts_own, res_no_attn_own, res_attn_own = {}, {}, {}
    own_outputs = []
    alpha_records = {}

    for img_id in OWN_TEST_IDS:
        row = own_id2row[img_id]
        x = own_feats[row : row + 1].to(device, dtype=torch.float32)
        toks_na = no_attn_model.greedy_decode(x, start_idx=vocab["start_idx"], end_idx=vocab["end_idx"], max_len=vocab["max_len"])[0]
        toks_a, alphas_a = attn_model.greedy_decode(
            x, start_idx=vocab["start_idx"], end_idx=vocab["end_idx"], max_len=vocab["max_len"], return_alphas=True
        )
        words_na = ids_to_tokens(toks_na, itos)
        words_a = ids_to_tokens(toks_a[0], itos)
        cap_na = " ".join(words_na)
        cap_a = " ".join(words_a)

        gts_own[img_id] = [clean_text(c) for c in own_refs_by_id[img_id]]
        res_no_attn_own[img_id] = [cap_na]
        res_attn_own[img_id] = [cap_a]
        own_outputs.append({
            "image_id": img_id,
            "file_name": f"{img_id}.jpg",
            "reference_1": own_refs_by_id[img_id][0],
            "no_attn_caption": cap_na,
            "spatial_attn_caption": cap_a,
        })
        # Pair words with their attention maps (skip special tokens if any)
        pairs = []
        for tid, amap in zip(toks_a[0], alphas_a[0]):
            w = itos[tid]
            if w not in ("<PAD>", "<START>", "<END>"):
                pairs.append((w, amap))
        alpha_records[img_id] = pairs

    # Select 3 visually clear self-captured test cases for attention overlay figure
    stopwords = {"a", "an", "the", "of", "in", "on", "at", "with", "and", "to", "is", "are", "next", "by", "from", "up", "for", "out", "down"}
    preferred = [11, 23, 27, 29, 25, 4]
    selected_cases = []
    for iid in preferred:
        if iid not in alpha_records:
            continue
        content_words = [(w, m) for w, m in alpha_records[iid] if w not in stopwords]
        if len(content_words) >= 3:
            selected_cases.append({
                "image_id": iid,
                "file_name": f"{iid}.jpg",
                "word_maps": content_words[:3],
            })
        if len(selected_cases) == 3:
            break

    make_overlay_figure(selected_cases, FIG_DIR / "attention_overlays.png")
    plot_attention_curves(no_attn_res, attn_res, FIG_DIR / "attention_training_curves.png")

    payload = {
        "subset": {"train_images": 8000, "val_images": 1000, "test_images": 1000, "epochs": 8, "seed": 42},
        "no_attention": no_attn_res,
        "spatial_attention": attn_res,
        "own_test_bleu": {
            "no_attention": compute_corpus_bleu(gts_own, res_no_attn_own),
            "spatial_attention": compute_corpus_bleu(gts_own, res_attn_own),
        },
        "own_test_outputs": own_outputs,
        "overlay_cases": [
            {"image_id": c["image_id"], "file_name": c["file_name"], "words": [w for w, _ in c["word_maps"]]}
            for c in selected_cases
        ],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ATTENTION COMPARISON (1,000-image COCO test subset) ===")
    print("No Attn:", json.dumps(no_attn_res["test_bleu"]))
    print("Spatial Attn:", json.dumps(attn_res["test_bleu"]))
    print("=== ATTENTION COMPARISON (21 self-captured test images) ===")
    print(json.dumps(payload["own_test_bleu"], indent=2))
    print("Overlay cases:", json.dumps(payload["overlay_cases"], ensure_ascii=False))


if __name__ == "__main__":
    main()
