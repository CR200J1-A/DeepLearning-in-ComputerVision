"""Vanilla RNN (tanh) and LSTM image captioning decoders with unified Greedy Decoding."""
import torch
from torch import nn


class VanillaRNNCaptioning(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        feat_dim: int = 2048,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.pad_idx = pad_idx

        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.img_to_h0 = nn.Linear(feat_dim, hidden_dim)
        self.rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            nonlinearity="tanh",
            batch_first=True,
        )
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, img_feats: torch.Tensor):
        return torch.tanh(self.img_to_h0(img_feats)).unsqueeze(0)

    def forward(self, img_feats: torch.Tensor, input_ids: torch.Tensor):
        h0 = self.init_hidden(img_feats)
        emb = self.embed(input_ids)
        out, _ = self.rnn(emb, h0)
        return self.fc_out(out)

    @torch.inference_mode()
    def greedy_decode(
        self,
        img_feats: torch.Tensor,
        start_idx: int = 2,
        end_idx: int = 3,
        max_len: int = 30,
    ):
        batch_size = img_feats.size(0)
        device = img_feats.device
        h = self.init_hidden(img_feats)
        cur_tok = torch.full((batch_size, 1), start_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        outputs = [[] for _ in range(batch_size)]

        for _ in range(max_len):
            emb = self.embed(cur_tok)
            out, h = self.rnn(emb, h)
            logits = self.fc_out(out[:, 0, :])
            next_tok = logits.argmax(dim=-1)
            next_list = next_tok.tolist()
            for i, tok in enumerate(next_list):
                if not finished[i]:
                    if tok == end_idx:
                        finished[i] = True
                    else:
                        outputs[i].append(tok)
            if finished.all():
                break
            cur_tok = next_tok.unsqueeze(1)
        return outputs


class LSTMCaptioning(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        feat_dim: int = 2048,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.pad_idx = pad_idx

        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.img_to_h0 = nn.Linear(feat_dim, hidden_dim)
        self.img_to_c0 = nn.Linear(feat_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def init_hidden(self, img_feats: torch.Tensor):
        h0 = torch.tanh(self.img_to_h0(img_feats)).unsqueeze(0)
        c0 = torch.tanh(self.img_to_c0(img_feats)).unsqueeze(0)
        return (h0, c0)

    def forward(self, img_feats: torch.Tensor, input_ids: torch.Tensor):
        state = self.init_hidden(img_feats)
        emb = self.embed(input_ids)
        out, _ = self.lstm(emb, state)
        return self.fc_out(out)

    @torch.inference_mode()
    def greedy_decode(
        self,
        img_feats: torch.Tensor,
        start_idx: int = 2,
        end_idx: int = 3,
        max_len: int = 30,
    ):
        batch_size = img_feats.size(0)
        device = img_feats.device
        state = self.init_hidden(img_feats)
        cur_tok = torch.full((batch_size, 1), start_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        outputs = [[] for _ in range(batch_size)]

        for _ in range(max_len):
            emb = self.embed(cur_tok)
            out, state = self.lstm(emb, state)
            logits = self.fc_out(out[:, 0, :])
            next_tok = logits.argmax(dim=-1)
            next_list = next_tok.tolist()
            for i, tok in enumerate(next_list):
                if not finished[i]:
                    if tok == end_idx:
                        finished[i] = True
                    else:
                        outputs[i].append(tok)
            if finished.all():
                break
            cur_tok = next_tok.unsqueeze(1)
        return outputs


def build_model(
    model_type: str,
    vocab_size: int,
    feat_dim: int = 2048,
    embed_dim: int = 256,
    hidden_dim: int = 512,
    pad_idx: int = 0,
):
    mt = model_type.lower()
    if mt == "rnn":
        return VanillaRNNCaptioning(vocab_size, feat_dim, embed_dim, hidden_dim, pad_idx)
    if mt == "lstm":
        return LSTMCaptioning(vocab_size, feat_dim, embed_dim, hidden_dim, pad_idx)
    raise ValueError(f"Unknown model_type: {model_type}")
