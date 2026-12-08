"""Discrete autoregressive (AR) token policy with RoboPolicy's exact observation stack.

TokenARTransformerNetwork subclasses FlowMatchingTransformerAttentionNetwork and keeps everything up to the action
head unchanged (DINOv2 cameras + query fusion, force-window tokens, state-history LSTM, modality dropout). Only the
action head differs: DiscreteARHead is the same AdaLN transformer (TransformerActionDecoderConfig: d_model, layers,
heads, FFN, dropout; AdaLNTransformerBlock with cross-attention to the observation context) with CAUSAL self-attention
over action tokens, a token embedding instead of the action projection, and logits over vocab + EOS instead of a
velocity. AdaLN conditioning = [learned constant (replaces the flow timestep embedding) | state embedding].
Training: teacher-forced cross-entropy on precomputed canvases (asat/token_codecs.py; PAD ignored).
Inference: greedy decoding (EOS masked for fixed-length reps), decoded by the representation's codec into
RoboPolicy's minmax action space, so the evaluator, processor and deployment server see the usual (B, 16, 8) actions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from policies.modules.policy_head.transformer import AdaLNTransformerBlock
from policies.modules.state.history_encoder import StateHistoryEncoder
from policies.policies.flow_policy_transformer import FlowMatchingTransformerAttentionNetwork


def _causal_block(block: AdaLNTransformerBlock, x: Tensor, cond: Tensor, context: Tensor, layer_idx: int) -> Tensor:
    """AdaLNTransformerBlock.forward with a causal mask on the self-attention (same parameters)."""
    sa_out, _ = block.self_attn(block.ada_norm1(x, cond), causal=True, layer_idx=layer_idx, cache_name="self")
    x = x + block.drop1(sa_out)
    ca_out, _ = block.cross_attn(block.ada_norm2(x, cond), context=context, layer_idx=layer_idx, cache_name="cross",
                                 static_kv=True)
    x = x + block.drop2(ca_out)
    return x + block.drop3(block.ff(block.ada_norm3(x, cond)))


class DiscreteARHead(nn.Module):
    def __init__(self, *, vocab: int, seq_len: int, context_dim: int, robot_state_dim: int, n_obs_steps: int,
                 model_cfg: Any) -> None:
        super().__init__()
        d, te = int(model_cfg.transformer_d_model), int(model_cfg.transformer_time_embed_dim)
        self.vocab, self.seq_len = int(vocab), int(seq_len)
        self.EOS, self.PAD, self.BOS = self.vocab, self.vocab + 1, self.vocab + 2
        self.use_state = bool(getattr(model_cfg, "use_state", True))
        self.n_obs_steps = int(n_obs_steps)
        self.tok_emb = nn.Embedding(self.vocab + 3, d)
        self.pos_embed = nn.Parameter(torch.randn(1, self.seq_len, d) * 0.02)
        self.cond_const = nn.Parameter(torch.zeros(1, te))
        enc_type = str(getattr(model_cfg, "state_encoder_type", "mean"))
        if enc_type == "mean":
            self.state_proj = nn.Linear(robot_state_dim, te)
            self.state_history_encoder = None
        else:
            self.state_proj = None
            self.state_history_encoder = StateHistoryEncoder(
                state_dim=robot_state_dim, history_steps=self.n_obs_steps, output_dim=te, encoder_type=enc_type,
                hidden_dim=int(getattr(model_cfg, "state_encoder_hidden_dim", 256)),
                num_layers=int(getattr(model_cfg, "state_encoder_num_layers", 1)),
                dropout=float(getattr(model_cfg, "state_encoder_dropout", 0.0)),
                relative_history=bool(getattr(model_cfg, "state_encoder_relative_history", False)))
        self.blocks = nn.ModuleList([
            AdaLNTransformerBlock(dim=d, num_heads=int(model_cfg.transformer_n_heads),
                                  ff_dim=int(model_cfg.transformer_ff_dim), cond_dim=2 * te, context_dim=context_dim,
                                  dropout=float(model_cfg.transformer_dropout),
                                  attention_dropout=float(model_cfg.transformer_attention_dropout))
            for _ in range(int(model_cfg.transformer_n_layers))])
        self.out_norm = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, self.vocab + 1)                     # action tokens + EOS

    def condition(self, robot_state: Tensor) -> Tensor:
        B = int(robot_state.shape[0])
        if not self.use_state:
            s = self.cond_const.new_zeros(B, self.cond_const.shape[1])
        elif self.state_history_encoder is None:
            s = self.state_proj(robot_state.mean(dim=1))
        else:
            s, _ = self.state_history_encoder.encode_components(robot_state)
        return torch.cat([self.cond_const.expand(B, -1).to(s.dtype), s], dim=-1)

    def forward(self, tokens_in: Tensor, *, context: Tensor, cond: Tensor) -> Tensor:
        T = int(tokens_in.shape[1])
        x = self.tok_emb(tokens_in) + self.pos_embed[:, :T]
        for i, block in enumerate(self.blocks):
            x = _causal_block(block, x, cond, context, i)
        return self.out_proj(self.out_norm(x))                            # (B, T, vocab + 1)


class TokenARTransformerNetwork(FlowMatchingTransformerAttentionNetwork):
    def __init__(self, *, codec, **kwargs) -> None:
        super().__init__(**kwargs)
        self.codec = codec
        self.policy_head = DiscreteARHead(vocab=codec.vocab, seq_len=codec.seq_len, context_dim=self.context_dim,
                                          robot_state_dim=self.robot_state_dim, n_obs_steps=self.n_obs_steps,
                                          model_cfg=self._config)
        if float(getattr(self._config, "state_trajectory_aux_weight", 0.0)) > 0 or \
                float(getattr(self._config, "state_alias_aux_weight", 0.0)) > 0:
            raise ValueError("state auxiliary losses are not supported by the token policy (they are 0 in this setup)")
        self._architecture_config["token_policy"] = codec.info()
        self.last_decode_valid = float("nan")
        self.use_grammar = True          # FAST / ActionCodec2 decode under their grammar (codec.allowed); others none

    def compute_loss(self, actions: Tensor, robot_state: Tensor, images: Tensor, task_indices: Tensor,
                     force: Tensor | None = None, flow_algo=None, token_ids: Tensor | None = None) -> Tensor:
        if token_ids is None:
            raise ValueError("token_ids missing: train through asat/train_token_policy.py (TokenInputAdapter)")
        state, imgs = self._apply_training_modality_dropout(robot_state, images)
        g = self.encode_observations(robot_state=state, images=imgs, task_indices=task_indices, force=force)
        head = self.policy_head
        tgt = token_ids.to(device=g["context"].device, dtype=torch.long)
        bos = torch.full((tgt.shape[0], 1), head.BOS, dtype=torch.long, device=tgt.device)
        logits = head(torch.cat([bos, tgt[:, :-1]], 1), context=g["context"], cond=head.condition(g["robot_state"]))
        loss = F.cross_entropy(logits.float().reshape(-1, head.vocab + 1), tgt.reshape(-1), ignore_index=head.PAD)
        self._last_loss_components = {"ce": float(loss.detach().item()), "total": float(loss.detach().item())}
        return loss

    @torch.no_grad()
    def generate_actions(self, *, robot_state: Tensor, images: Tensor, task_indices: Tensor,
                         force: Tensor | None = None, batch_size: int | None = None, flow_algo=None,
                         guidance_scale: float | None = None, uncond_task_indices: Tensor | None = None) -> Tensor:
        g = self.encode_observations(robot_state=robot_state, images=images, task_indices=task_indices, force=force)
        head, codec = self.policy_head, self.codec
        cond = head.condition(g["robot_state"])
        B, dev = int(robot_state.shape[0]), robot_state.device
        seq = torch.full((B, 1), head.BOS, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        grammar = getattr(codec, "allowed", None) if self.use_grammar else None
        for _ in range(head.seq_len):
            logits = head(seq, context=g["context"], cond=cond)[:, -1].float()
            if not codec.variable:
                logits[:, head.EOS] = -math.inf
            if grammar is not None:                                       # grammar-constrained decoding
                m = grammar([r for r in seq[:, 1:].tolist()])
                m[~m.any(1), head.EOS] = True                             # dead end: stop (decodes invalid -> hold)
                logits[~torch.from_numpy(m).to(logits.device)] = -math.inf
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, head.PAD), nxt)
            done = done | (nxt == head.EOS)
            seq = torch.cat([seq, nxt[:, None]], 1)
            if codec.variable and bool(done.all()):
                break
        rows = []
        for r in seq[:, 1:].tolist():
            rows.append([t for t in r[:r.index(head.EOS)]] if head.EOS in r else [t for t in r if t < head.vocab])
        x01, valid = codec.decode(rows)
        self.last_decode_valid = float(valid.mean())
        return torch.from_numpy(x01).to(device=dev, dtype=robot_state.dtype)


class SplineFMTransformerNetwork(FlowMatchingTransformerAttentionNetwork):
    """RoboPolicy's flow-matching transformer policy, unchanged, predicting the 11 x 6 ASAT control points
    (minmax scale, asat/token_codecs.SplineCtrl) instead of the 16 x 8 action chunk; generate_actions decodes the
    sampled control points to the (B, 16, 8) chunk."""

    def __init__(self, *, ctrl, **kwargs) -> None:
        kwargs.update(action_dim=ctrl.dim, horizon=ctrl.n_ctrl)
        super().__init__(**kwargs)
        self.ctrl = ctrl
        self._architecture_config["spline_fm"] = ctrl.info()

    def compute_loss(self, actions: Tensor, robot_state: Tensor, images: Tensor, task_indices: Tensor,
                     force: Tensor | None = None, flow_algo=None, ctrl: Tensor | None = None) -> Tensor:
        if ctrl is None:
            raise ValueError("ctrl missing: train through asat/train_token_policy.py (TokenInputAdapter)")
        return super().compute_loss(actions=ctrl.to(actions.device, actions.dtype), robot_state=robot_state,
                                    images=images, task_indices=task_indices, force=force, flow_algo=flow_algo)

    def generate_actions(self, **kwargs) -> Tensor:
        return self.ctrl.decode(super().generate_actions(**kwargs))


@dataclass
class TokenInputAdapter:
    """ImageInputAdapter + the sample's precomputed target (token canvas, or spline control points with
    out_key='ctrl'), looked up by demo_key / frame_idx. Every lookup is checked against the batch: the table's chunk
    must equal batch['actions'] (processor minmax space)."""
    base: Any
    table: Any
    atol: float = 1e-4
    out_key: str = "token_ids"

    def pack_train(self, batch: dict[str, Any]) -> dict[str, Tensor]:
        out = self.base.pack_train(batch)
        acts = out["actions"]
        out[self.out_key] = self.table.lookup(batch["demo_key"], batch["frame_idx"]).to(acts.device)
        ref = self.table.lookup_chunk(batch["demo_key"], batch["frame_idx"]).to(acts.device, acts.dtype)
        err = (ref - acts).abs().max().item()
        if err > self.atol:
            raise RuntimeError(f"token table misaligned with the loader batch (max |chunk diff| {err:.3g})")
        return out

    def pack_infer(self, batch: dict[str, Any]) -> dict[str, Tensor]:
        return self.base.pack_infer(batch)
