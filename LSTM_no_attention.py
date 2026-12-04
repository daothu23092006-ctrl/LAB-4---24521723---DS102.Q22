import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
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

        self.decoder = nn.LSTM(
            input_size=d_model,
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

    def encoding(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embedded_x = self.src_embedding(x) # (bs, len, dim)
        bs, _, dim = embedded_x.shape

        lengths = (x != self.vocab.pad_idx).sum(dim=-1).cpu()
        packed_x = pack_padded_sequence(embedded_x, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, c_n) = self.encoder(packed_x) # (2 * layers, bs, dim)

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

        return (h_0.contiguous(), c_0.contiguous())

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.train()
        dec_state = self.encoding(x)

        # teacher-forcing mechanism
        dec_input = y[:, :-1]
        dec_target = y[:, 1:]
        _, tgt_len = dec_input.shape
        logits = []
        for ith in range(tgt_len):
            y_ith = dec_input[:, ith].unsqueeze(-1) # (bs, 1)
            dec_state, logit = self.forward_step(y_ith, dec_state)
            logits.append(logit.unsqueeze(1))

        logits = torch.cat(logits, dim=1) # (bs, tgt_len, total_tgt_tokens)

        loss = self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), dec_target.reshape(-1, ))

        return loss

    def forward_step(
            self,
            input_ids: torch.Tensor,
            dec_state: Tuple[torch.Tensor, torch.Tensor]
        ):

        embedded_input = self.tgt_embedding(input_ids) # (bs, 1, dim)
        dec_output, dec_state = self.decoder(embedded_input, dec_state)
        # get the last hidden states
        logit = self.output_head(dec_output[:, -1]) # (bs, total_tgt_tokens)

        return dec_state, logit

    def predict(self, x: torch.Tensor, max_len: int = 100) -> torch.Tensor:
        self.eval()
        dec_state = self.encoding(x)

        bs = x.shape[0]
        y_ith = torch.zeros((bs, 1)).fill_(self.vocab.bos_idx).long().to(x.device) # (bs, 1)
        mark_eos = torch.zeros((bs, )).bool().to(x.device) # (bs, )
        outputs = []
        for _ in range(max_len):
            dec_state, logit = self.forward_step(y_ith, dec_state)
            y_ith = logit.argmax(dim=-1).long() # (bs, )
            y_ith = y_ith.masked_fill(mark_eos, self.vocab.pad_idx)
            outputs.append(y_ith.unsqueeze(-1))

            mark_eos = mark_eos | (y_ith == self.vocab.eos_idx)
            if all(mark_eos.tolist()):
                break

            y_ith = y_ith.unsqueeze(-1) # (bs, 1)

        outputs = torch.cat(outputs, dim=-1)

        return outputs # (bs, length)
