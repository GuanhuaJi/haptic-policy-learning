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
from policies.modules.transformer.transformer import KVCache
from policies.modules.state.history_encoder import StateHistoryEncoder
from policies.policies.flow_policy_transformer import FlowMatchingTransformerAttentionNetwork
from rtc import euler_flow


def _causal_block(block: AdaLNTransformerBlock, x: Tensor, cond: Tensor, context: Tensor, layer_idx: int,
                  cache: KVCache | None = None) -> Tensor:
    """AdaLNTransformerBlock.forward with a causal mask on the self-attention (same parameters). With `cache`, the
    self-attention K/V of earlier tokens and the projected context K/V are reused (incremental decoding)."""
    sa_out, _ = block.self_attn(block.ada_norm1(x, cond), causal=True, cache=cache, layer_idx=layer_idx,
                                cache_name="self")
    x = x + block.drop1(sa_out)
    ca_out, _ = block.cross_attn(block.ada_norm2(x, cond), context=context, cache=cache, layer_idx=layer_idx,
                                 cache_name="cross", static_kv=True)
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

    def forward(self, tokens_in: Tensor, *, context: Tensor, cond: Tensor, cache: KVCache | None = None,
                offset: int = 0) -> Tensor:
        """tokens_in (B, T) at positions offset .. offset + T - 1 -> logits (B, T, vocab + 1)."""
        T = int(tokens_in.shape[1])
        x = self.tok_emb(tokens_in) + self.pos_embed[:, offset:offset + T]
        for i, block in enumerate(self.blocks):
            x = _causal_block(block, x, cond, context, i, cache)
        return self.out_proj(self.out_norm(x))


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
        self.use_cache = True            # KV-cached incremental decoding
        self.rtc_cond: dict | None = None
        self.rtc_last: dict | None = None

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
        """Greedy AR decoding with a KV cache. self.rtc_cond = {"prefix_tokens": (B, P)} forces the first P tokens
        (RTC hand-off, asat/rtc.py); FAST / ActionCodec2 are grammar-constrained. self.use_cache = False recomputes
        the whole prefix every step (reference path)."""
        g = self.encode_observations(robot_state=robot_state, images=images, task_indices=task_indices, force=force)
        head, codec = self.policy_head, self.codec
        cond = head.condition(g["robot_state"])
        B, dev = int(robot_state.shape[0]), robot_state.device
        prefix = (self.rtc_cond or {}).get("prefix_tokens")
        seq = torch.full((B, 1), head.BOS, dtype=torch.long, device=dev)
        if prefix is not None:
            seq = torch.cat([seq, torch.as_tensor(prefix, dtype=torch.long, device=dev)], 1)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        grammar = getattr(codec, "allowed", None) if self.use_grammar else None
        cache = KVCache() if self.use_cache else None
        fed = 0                                                            # tokens already in the cache
        while seq.shape[1] - 1 < head.seq_len:
            if cache is None:
                logits = head(seq, context=g["context"], cond=cond)[:, -1].float()
            else:
                logits = head(seq[:, fed:], context=g["context"], cond=cond, cache=cache, offset=fed)[:, -1].float()
                fed = seq.shape[1]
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
        self.rtc_last = {"tokens": rows, "x01": x01}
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
        self.rtc_cond: dict | None = None
        self.rtc_last: dict | None = None

    def compute_loss(self, actions: Tensor, robot_state: Tensor, images: Tensor, task_indices: Tensor,
                     force: Tensor | None = None, flow_algo=None, ctrl: Tensor | None = None) -> Tensor:
        if ctrl is None:
            raise ValueError("ctrl missing: train through asat/train_token_policy.py (TokenInputAdapter)")
        return super().compute_loss(actions=ctrl.to(actions.device, actions.dtype), robot_state=robot_state,
                                    images=images, task_indices=task_indices, force=force, flow_algo=flow_algo)

    @torch.no_grad()
    def generate_actions(self, *, robot_state: Tensor, images: Tensor, task_indices: Tensor,
                         force: Tensor | None = None, batch_size: int | None = None, flow_algo=None,
                         guidance_scale: float | None = None, uncond_task_indices: Tensor | None = None) -> Tensor:
        """Same Euler sampler as RoboPolicy (asat/rtc.euler_flow). self.rtc_cond = {"known_ctrl01": (B, m, 6)} adds
        Pi-GDM guidance toward the first m control points (RTC hand-off by subdivision) with a HARD mask (weight 1 on
        those rows, 0 elsewhere): no soft conditioning / decaying weights, unlike RTC on raw actions."""
        flow_algo = flow_algo or self.flow_algo
        g = self.encode_observations(robot_state=robot_state, images=images, task_indices=task_indices, force=force)
        B = int(robot_state.shape[0])
        noise = torch.randn(B, self.horizon, self.action_dim, device=robot_state.device, dtype=robot_state.dtype)
        known = (self.rtc_cond or {}).get("known_ctrl01")
        if known is None:
            c = euler_flow(self, g, noise, flow_algo)
        else:
            kt = torch.as_tensor(known, device=noise.device, dtype=noise.dtype)
            tgt = torch.zeros_like(noise)
            tgt[:, :kt.shape[1]] = kt
            w = torch.zeros(self.horizon, device=noise.device, dtype=noise.dtype)
            w[:kt.shape[1]] = 1.0
            c = euler_flow(self, g, noise, flow_algo, target=tgt, weights=w)
        self.rtc_last = {"ctrl01": c.float().cpu().numpy()}
        return self.ctrl.decode(c)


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


class RawFMRTCNetwork(FlowMatchingTransformerAttentionNetwork):
    """RoboPolicy's flow-matching policy, unchanged weights and sampler; self.rtc_cond = {"target": (B, 16, 8),
    "weights": (16,)} turns sampling into RTC (Black et al. 2025, Pi-GDM guidance, asat/rtc.euler_flow)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.rtc_cond: dict | None = None
        self.rtc_last: dict | None = None

    @torch.no_grad()
    def generate_actions(self, *, robot_state: Tensor, images: Tensor, task_indices: Tensor,
                         force: Tensor | None = None, batch_size: int | None = None, flow_algo=None,
                         guidance_scale: float | None = None, uncond_task_indices: Tensor | None = None) -> Tensor:
        cond = self.rtc_cond or {}
        if "target" not in cond:
            x = super().generate_actions(robot_state=robot_state, images=images, task_indices=task_indices,
                                         force=force, batch_size=batch_size, flow_algo=flow_algo,
                                         guidance_scale=guidance_scale, uncond_task_indices=uncond_task_indices)
        else:
            flow_algo = flow_algo or self.flow_algo
            g = self.encode_observations(robot_state=robot_state, images=images, task_indices=task_indices,
                                         force=force)
            B = int(robot_state.shape[0])
            noise = torch.randn(B, self.horizon, self.action_dim, device=robot_state.device, dtype=robot_state.dtype)
            tgt = torch.as_tensor(cond["target"], device=noise.device, dtype=noise.dtype)
            w = torch.as_tensor(cond["weights"], device=noise.device, dtype=noise.dtype)
            x = euler_flow(self, g, noise, flow_algo, target=tgt, weights=w)
        self.rtc_last = {"x01": x.float().cpu().numpy()}
        return x
