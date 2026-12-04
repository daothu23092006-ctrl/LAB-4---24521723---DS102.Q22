import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Tuple

from vocab import Vocab

class Seq2seqLSTM(nn.Module):
    def __init__(self,
                 d_model: int,
                 n_encoder: int,
                 n_decoder: int,
                 dropout: float,
                 vocab: Vocab
    ):
        super().__init__()

        self.vocab = vocab
        self.n_encoder = n_encoder
        self.n_decoder = n_decoder

        self.src_embedding = nn.Embedding(
            num_embeddings=vocab.total_src_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx
        )

        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )

        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx
        )

        # general score: h_t^T W_a h_s
        self.W_a = nn.Linear(
            in_features=2*d_model,
            out_features=d_model,
            bias=False
        )
        # h~_t = tanh(W_c [c_t; h_t])
        self.W_c = nn.Linear(
            in_features=3*d_model,
            out_features=d_model,
            bias=False
        )

        # input feeding: [y_{t-1}; h~_{t-1}]
        self.decoder = nn.LSTM(
            input_size=2*d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

        self.output_head = nn.Linear(
            in_features=d_model,
            out_features=vocab.total_tgt_tokens
        )
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encoding(self, x: torch.Tensor):
        embedded_x = self.src_embedding(x) # (bs, len, dim)
        bs, l, dim = embedded_x.shape

        src_mask = (x == self.vocab.pad_idx) # (bs, len)
        lengths = (~src_mask).sum(dim=-1).cpu()
        packed_x = pack_padded_sequence(embedded_x, lengths, batch_first=True, enforce_sorted=False)
        packed_hidden_states, (h_n, c_n) = self.encoder(packed_x) # (2 * layers, bs, dim)
        enc_hidden_states, _ = pad_packed_sequence(packed_hidden_states, batch_first=True, total_length=l) # (bs, len, 2*dim)

        # combine the forward and backward directions
        h_n = h_n.reshape(self.n_encoder, 2, bs, dim).sum(dim=1) # (layers, bs, dim)
        c_n = c_n.reshape(self.n_encoder, 2, bs, dim).sum(dim=1) # (layers, bs, dim)

        if self.n_encoder >= self.n_decoder:
            h_0 = h_n[:self.n_decoder]
            c_0 = c_n[:self.n_decoder]
        else:
            pad = torch.zeros((self.n_decoder - self.n_encoder, bs, dim)).to(x.device)
            h_0 = torch.cat([h_n, pad], dim=0)
            c_0 = torch.cat([c_n, pad], dim=0)

        return enc_hidden_states, (h_0.contiguous(), c_0.contiguous()), src_mask

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.train()
        enc_hidden_states, dec_state, src_mask = self.encoding(x)
        h_attn = torch.zeros_like(dec_state[0][-1]) # (bs, dim)

        # teacher-forcing mechanism
        dec_input = y[:, :-1]
        dec_target = y[:, 1:]
        _, tgt_len = dec_input.shape
        logits = []
        for ith in range(tgt_len):
            y_ith = dec_input[:, ith].unsqueeze(-1) # (bs, 1)
            dec_state, h_attn, logit = self.forward_step(y_ith, enc_hidden_states, dec_state, h_attn, src_mask)
            logits.append(logit.unsqueeze(1))

        logits = torch.cat(logits, dim=1) # (bs, tgt_len, total_tgt_tokens)

        loss = self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), dec_target.reshape(-1, ))

        return loss

    def aligning(self, query: torch.Tensor, k_v: torch.Tensor, src_mask: torch.Tensor):
        '''
            query: (bs, dim)
            k_v: (bs, len, 2*dim)
            src_mask: (bs, len)
        '''
        a = torch.bmm(self.W_a(k_v), query.unsqueeze(-1)).squeeze(-1) # (bs, len)
        a = a.masked_fill(src_mask, float("-inf"))
        a = nn.functional.softmax(a, dim=-1) # (bs, len)
        context = (a.unsqueeze(-1) * k_v).sum(1) # (bs, 2*dim)

        return context

    def forward_step(
            self,
            input_ids: torch.Tensor,
            enc_hidden_states: torch.Tensor,
            dec_state: Tuple[torch.Tensor, torch.Tensor],
            h_attn: torch.Tensor,
            src_mask: torch.Tensor
        ):

        embedded_input = self.tgt_embedding(input_ids) # (bs, 1, dim)
        rnn_input = torch.cat([embedded_input, h_attn.unsqueeze(1)], dim=-1) # (bs, 1, 2*dim)
        dec_output, dec_state = self.decoder(rnn_input, dec_state)
        h_t = dec_output[:, -1] # (bs, dim)
        context = self.aligning(h_t, enc_hidden_states, src_mask) # (bs, 2*dim)
        h_attn = torch.tanh(self.W_c(torch.cat([context, h_t], dim=-1))) # (bs, dim)
        logit = self.output_head(h_attn) # (bs, total_tgt_tokens)

        return dec_state, h_attn, logit

    def predict(self, x: torch.Tensor, max_len: int = 100) -> torch.Tensor:
        self.eval()
        enc_hidden_states, dec_state, src_mask = self.encoding(x)
        h_attn = torch.zeros_like(dec_state[0][-1]) # (bs, dim)

        bs = x.shape[0]
        y_ith = torch.zeros((bs, 1)).fill_(self.vocab.bos_idx).long().to(x.device) # (bs, 1)
        mark_eos = torch.zeros((bs, )).bool().to(x.device) # (bs, )
        outputs = []
        for _ in range(max_len):
            dec_state, h_attn, logit = self.forward_step(y_ith, enc_hidden_states, dec_state, h_attn, src_mask)
            y_ith = logit.argmax(dim=-1).long() # (bs, )
            y_ith = y_ith.masked_fill(mark_eos, self.vocab.pad_idx)
            outputs.append(y_ith.unsqueeze(-1))

            mark_eos = mark_eos | (y_ith == self.vocab.eos_idx)
            if all(mark_eos.tolist()):
                break

            y_ith = y_ith.unsqueeze(-1) # (bs, 1)

        outputs = torch.cat(outputs, dim=-1)

        return outputs # (bs, length)
