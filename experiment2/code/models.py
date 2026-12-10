"""定义图像描述任务的两种序列解码器：Vanilla RNN（tanh）与 LSTM。"""

import torch
from torch import nn


class VanillaRNNCaptioning(nn.Module):
    """Image Feature -> Linear -> h0; Word Embedding -> nn.RNN(tanh) -> Linear -> Vocab."""

    def __init__(self, vocab_size: int, embed_dim: int = 256, hidden_dim: int = 512, feat_dim: int = 2048, pad_idx: int = 0):
        super().__init__()
        self.init_h = nn.Linear(feat_dim, hidden_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = nn.RNN(embed_dim, hidden_dim, nonlinearity="tanh", batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, img_features: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        h0 = torch.tanh(self.init_h(img_features)).unsqueeze(0)  # (1, B, H)
        emb = self.embedding(captions_in)  # (B, L, E)
        out, _ = self.rnn(emb, h0)  # (B, L, H)
        return self.fc_out(out)  # (B, L, V)

    @torch.inference_mode()
    def greedy_decode(self, img_feature: torch.Tensor, start_id: int, end_id: int, max_len: int = 30):
        if img_feature.dim() == 1:
            img_feature = img_feature.unsqueeze(0)
        h = torch.tanh(self.init_h(img_feature)).unsqueeze(0)
        cur_token = torch.full((img_feature.size(0), 1), start_id, dtype=torch.long, device=img_feature.device)
        generated = []
        for _ in range(max_len):
            emb = self.embedding(cur_token)
            out, h = self.rnn(emb, h)
            next_id = self.fc_out(out[:, -1, :]).argmax(dim=-1)
            tok = int(next_id.item())
            if tok == end_id:
                break
            generated.append(tok)
            cur_token = next_id.unsqueeze(1)
        return generated


class LSTMCaptioning(nn.Module):
    """Image Feature -> Linear -> (h0, c0); Word Embedding -> nn.LSTM -> Linear -> Vocab."""

    def __init__(self, vocab_size: int, embed_dim: int = 256, hidden_dim: int = 512, feat_dim: int = 2048, pad_idx: int = 0):
        super().__init__()
        self.init_h = nn.Linear(feat_dim, hidden_dim)
        self.init_c = nn.Linear(feat_dim, hidden_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, img_features: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        h0 = torch.tanh(self.init_h(img_features)).unsqueeze(0)
        c0 = torch.tanh(self.init_c(img_features)).unsqueeze(0)
        emb = self.embedding(captions_in)
        out, _ = self.lstm(emb, (h0, c0))
        return self.fc_out(out)

    @torch.inference_mode()
    def greedy_decode(self, img_feature: torch.Tensor, start_id: int, end_id: int, max_len: int = 30):
        if img_feature.dim() == 1:
            img_feature = img_feature.unsqueeze(0)
        h = torch.tanh(self.init_h(img_feature)).unsqueeze(0)
        c = torch.tanh(self.init_c(img_feature)).unsqueeze(0)
        cur_token = torch.full((img_feature.size(0), 1), start_id, dtype=torch.long, device=img_feature.device)
        generated = []
        for _ in range(max_len):
            emb = self.embedding(cur_token)
            out, (h, c) = self.lstm(emb, (h, c))
            next_id = self.fc_out(out[:, -1, :]).argmax(dim=-1)
            tok = int(next_id.item())
            if tok == end_id:
                break
            generated.append(tok)
            cur_token = next_id.unsqueeze(1)
        return generated
