import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeAwareAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        self.time_weight = nn.Parameter(torch.full((num_heads, 1, 1), -2.0))

    def forward(self, query, key, value, allow=None, time_matrix=None):
        """allow: (B, S, S) bool, True = query i được phép nhìn key j."""
        B = query.size(0)
        Q = self.q_linear(query).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_linear(key).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_linear(value).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if time_matrix is not None:
            scores = scores - F.softplus(self.time_weight) * torch.log1p(time_matrix.unsqueeze(1))
        if allow is not None:
            scores = scores.masked_fill(~allow.unsqueeze(1), float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.out_linear(out)


class SAINTPlus(nn.Module):
    def __init__(self, question_tags, num_feats, num_exercises=15000,
                 d_model=256, num_heads=8, num_layers=4, dropout=0.1,
                 use_lstm=True, use_time_attn=True):
        super().__init__()
        self.d_model = d_model
        self.use_lstm = use_lstm
        self.use_time_attn = use_time_attn
        self.register_buffer('question_tags', question_tags.long())
        num_tags = int(question_tags.max().item()) + 1

        self.exercise_embed = nn.Embedding(num_exercises, d_model, padding_idx=0)
        self.tag_embed = nn.Embedding(num_tags, d_model, padding_idx=0)
        self.correctness_embed = nn.Embedding(3, d_model)
        self.elapsed_time_embed = nn.Linear(1, d_model)
        self.lag_time_embed = nn.Linear(1, d_model)
        self.pos_embed = nn.Embedding(512, d_model)
        self.part_embed = nn.Embedding(8, d_model, padding_idx=0)
        self.explain_embed = nn.Embedding(3, d_model, padding_idx=0)
        self.diff_embed = nn.Linear(1, d_model)
        self.user_acc_embed = nn.Linear(1, d_model)
        self.feat_embed = nn.Sequential(nn.Linear(num_feats, d_model), nn.ReLU(), nn.Linear(d_model, d_model))

        self.enc_dense = nn.Linear(d_model * 8, d_model)
        self.dec_dense = nn.Linear(d_model * 6, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.time_aware_attn = TimeAwareAttention(d_model, num_heads)

        if use_lstm:
            # nhánh LSTM mã hóa thứ tự lịch sử (hướng của đội hạng 1 và hạng 2 Riiid)
            self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
            self.lstm_norm = nn.LayerNorm(d_model)
            self.lstm_to_mem = nn.Linear(d_model, d_model)
            self.lstm_to_q = nn.Linear(d_model, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.decoder_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model))
        self.fc_out = nn.Linear(d_model, 1)

    def item_embed(self, ex_id):
        tags = self.question_tags[ex_id]
        e = self.tag_embed(tags)
        m = (tags != 0).unsqueeze(-1).to(e.dtype)
        return self.exercise_embed(ex_id) + (e * m).sum(2) / m.sum(2).clamp(min=1.0)

    def forward(self, ex_id, corr, el_time, lg_time, part, explain, diff, user_acc, time_min, feats, bstart):
        """
        bstart[b, i] = vị trí của dòng đầu BUNDLE chứa dòng i (trong cùng chuỗi).
        Bộ nhớ ở vị trí j chứa thông tin của các dòng <= j-1 (đã dịch 1 bước). Vì vậy câu hỏi i chỉ được nhìn
        bộ nhớ ở các vị trí j <= bstart[i]: khi đó nó chỉ thấy các bundle TRƯỚC, không thấy đáp án của
        các câu cùng bundle (đúng như khi chấm trên Kaggle, nơi đáp án cả bundle chỉ lộ ra sau khi nộp).
        """
        B, S = ex_id.shape
        device = ex_id.device
        causal_mask = torch.tril(torch.ones(S, S, device=device))
        pos_emb = self.pos_embed(torch.arange(0, S, device=device).unsqueeze(0).expand_as(ex_id))

        def shift_long(x):
            return torch.cat([torch.zeros((B, 1), dtype=torch.long, device=device), x[:, :-1]], dim=1)

        def shift_float(x):
            z = torch.zeros((B, 1) + tuple(x.shape[2:]), dtype=x.dtype, device=device)
            return torch.cat([z, x[:, :-1]], dim=1)

        item = self.item_embed(ex_id)
        feat_emb = self.feat_embed(feats)

        enc_concat = torch.cat([
            shift_float(item),
            self.correctness_embed(shift_long(corr.long() + 1)),
            self.elapsed_time_embed(shift_float(el_time).unsqueeze(-1)),
            self.part_embed(shift_long(part)),
            self.explain_embed(shift_long(explain)),
            self.diff_embed(shift_float(diff).unsqueeze(-1)),
            self.user_acc_embed(shift_float(user_acc).unsqueeze(-1)),
            shift_float(feat_emb),
        ], dim=-1)
        history_emb = self.dropout(self.enc_dense(enc_concat) + pos_emb)
        memory = self.encoder(history_emb, mask=(causal_mask == 0))
        lstm_ctx = None
        if self.use_lstm:
            # h[j] chỉ phụ thuộc token <= j (tức các dòng <= j-1), giống memory[j] -> cùng mặt nạ bundle.
            h = self.lstm_norm(self.lstm(history_emb)[0])
            memory = memory + self.lstm_to_mem(h)
            # trạng thái LSTM tại đầu bundle của từng câu hỏi (như "fancy indexing" của đội hạng 2)
            lstm_ctx = torch.gather(h, 1, bstart.unsqueeze(-1).expand(-1, -1, self.d_model))

        dec_concat = torch.cat([
            item,
            self.lag_time_embed(lg_time.unsqueeze(-1)),
            self.part_embed(part),
            self.diff_embed(diff.unsqueeze(-1)),
            self.user_acc_embed(user_acc.unsqueeze(-1)),
            feat_emb,
        ], dim=-1)
        query = self.dec_dense(dec_concat) + pos_emb
        if lstm_ctx is not None:
            query = query + self.lstm_to_q(lstm_ctx)
        query = self.dropout(query)

        # mặt nạ bundle: i được nhìn j khi j <= bstart[i]
        allow = torch.arange(S, device=device).view(1, 1, S) <= bstart.unsqueeze(2)
        time_matrix = torch.abs(time_min.unsqueeze(2) - time_min.unsqueeze(1)) if self.use_time_attn else None
        attn_out = self.time_aware_attn(query, memory, memory, allow=allow, time_matrix=time_matrix)

        out = self.norm1(query + self.dropout(attn_out))
        out = self.norm2(out + self.dropout(self.decoder_ffn(out)))
        return self.fc_out(out).squeeze(-1)
