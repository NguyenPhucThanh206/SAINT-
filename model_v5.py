"""SAINT+ history encoder with optional LSTM and historical answer choices."""
import torch
from torch import nn

from model_v4 import SAINTPlus as SAINTPlusV4


class V4Baseline(SAINTPlusV4):
    """Run the original v4 forward pass on the v5 storage schema."""
    def forward(self, batch):
        return super().forward(
            batch['nn_content_id'], batch['nn_correctness'], batch['nn_elapsed'],
            batch['nn_lag_time'], batch['nn_part'], batch['nn_had_explanation'],
            batch['difficulty'], batch['user_acc'], batch['nn_time_min'],
            batch['rolling_features'], batch['nn_bundle_start'])


class SAINTPlus(SAINTPlusV4):
    def __init__(self, question_tags, num_feats, use_answer=True, use_rolling=True,
                 feature_dropout=0.0, **kwargs):
        super().__init__(question_tags, num_feats, **kwargs)
        self.use_answer = use_answer
        self.use_rolling = use_rolling
        self.feature_dropout = nn.Dropout(feature_dropout)
        if use_answer:
            self.answer_embed = nn.Embedding(6, self.d_model, padding_idx=0)
            self.enc_dense = nn.Linear(self.d_model * 9, self.d_model)

    def forward(self, batch):
        ex = batch['nn_content_id']
        size, length = ex.shape
        if length > self.pos_embed.num_embeddings:
            raise ValueError('Sequence exceeds positional embedding capacity')
        positions = torch.arange(length, device=ex.device)
        pos = self.pos_embed(positions).unsqueeze(0)

        def shift(value):
            return torch.cat([torch.zeros_like(value[:, :1]), value[:, :-1]], dim=1)

        feats = batch['rolling_features']
        diff, acc = batch['difficulty'], batch['user_acc']
        if not self.use_rolling:
            feats, diff, acc = torch.zeros_like(feats), torch.zeros_like(diff), torch.zeros_like(acc)
        item = self.item_embed(ex)
        feat = self.feat_embed(self.feature_dropout(feats))
        history = [shift(item), self.correctness_embed(shift(batch['nn_correctness'].long() + 1)),
                   self.elapsed_time_embed(shift(batch['nn_elapsed']).unsqueeze(-1)),
                   self.part_embed(shift(batch['nn_part'])),
                   self.explain_embed(shift(batch['nn_had_explanation'])),
                   self.diff_embed(shift(diff).unsqueeze(-1)),
                   self.user_acc_embed(shift(acc).unsqueeze(-1)), shift(feat)]
        if self.use_answer:
            history.append(self.answer_embed(shift(batch['nn_user_answer'])))
        embedded = self.dropout(self.enc_dense(torch.cat(history, dim=-1)) + pos)
        causal = positions.unsqueeze(0) > positions.unsqueeze(1)
        # Key j represents row j-1. Key 0 is an always-visible BOS, never padding.
        history_valid = shift(ex) != 0
        history_valid[:, 0] = True
        memory = self.encoder(embedded, mask=causal, src_key_padding_mask=~history_valid)
        start = batch['nn_bundle_start']
        lstm_ctx = None
        if self.use_lstm:
            hidden = self.lstm_norm(self.lstm(embedded)[0])
            memory = memory + self.lstm_to_mem(hidden)
            lstm_ctx = hidden.gather(1, start.unsqueeze(-1).expand(-1, -1, self.d_model))
        query = self.dec_dense(torch.cat([
            item, self.lag_time_embed(batch['nn_lag_time'].unsqueeze(-1)),
            self.part_embed(batch['nn_part']), self.diff_embed(diff.unsqueeze(-1)),
            self.user_acc_embed(acc.unsqueeze(-1)), feat], dim=-1)) + pos
        if lstm_ctx is not None:
            query = query + self.lstm_to_q(lstm_ctx)
        query = self.dropout(query)
        allow = (positions.view(1, 1, length) <= start.unsqueeze(-1)) & history_valid.unsqueeze(1)
        delta = None
        if self.use_time_attn:
            # Align timestamps with shifted history, rather than the next row.
            time = batch['nn_time_min']
            delta = (time.unsqueeze(2) - shift(time).unsqueeze(1)).abs()
        attended = self.time_aware_attn(query, memory, memory, allow=allow, time_matrix=delta)
        result = self.norm1(query + self.dropout(attended))
        result = self.norm2(result + self.dropout(self.decoder_ffn(result)))
        return self.fc_out(result).squeeze(-1)
