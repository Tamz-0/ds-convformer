"""
DS-ConvFormer: dual-stream CNN-Transformer for MCI-to-AD conversion prediction.

Global stream : 3D ResNet-18 (GroupNorm + Squeeze-Excitation + stochastic depth) on the whole brain.
Local stream  : weight-shared 3D CNN on left / right hippocampal patches + |L - R| asymmetry tokens.
Fusion        : transformer layers (self-attention over all tokens + cross-attention local -> global).
Conditioning  : FiLM on age, sex, education, APOE4 (no cognitive scores - avoids label circularity).
Heads         : conversion logit + auxiliary hippocampal volume regression (L, R).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    img_size: int = 128          # whole-brain input is img_size^3
    patch_size: int = 48         # each hippocampal patch is patch_size^3
    in_channels: int = 1
    dim: int = 256               # token / transformer width
    depth: int = 4               # transformer layers
    heads: int = 8
    mlp_ratio: float = 2.0
    attn_dropout: float = 0.1
    head_dropout: float = 0.3
    drop_path: float = 0.1       # max stochastic depth rate in the ResNet
    n_clinical: int = 4          # age, sex, education, apoe4
    use_clinical: bool = True    # False -> MRI-only ablation (FiLM disabled)
    use_local: bool = True       # False -> global-only ablation
    use_global: bool = True      # False -> local-only ablation
    use_asymmetry: bool = True
    use_cross_attn: bool = True  # False -> plain self-attention fusion
    n_aux: int = 2               # hippocampal volume (left, right)
    gn_groups: int = 8


# --------------------------------------------------------------------------- building blocks
def gn(channels: int, groups: int) -> nn.GroupNorm:
    g = min(groups, channels)
    while channels % g:
        g -= 1
    return nn.GroupNorm(g, channels)


class DropPath(nn.Module):
    """Stochastic depth: randomly drops the residual branch per sample."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)
        return x * mask / keep


class SE3D(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, c: int, r: int = 16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(c, max(c // r, 8)), nn.ReLU(inplace=True),
            nn.Linear(max(c // r, 8), c), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).view(x.shape[0], -1, 1, 1, 1)


class BasicBlock3D(nn.Module):
    def __init__(self, cin, cout, stride, groups, drop_path):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = gn(cout, groups)
        self.conv2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = gn(cout, groups)
        self.se = SE3D(cout)
        self.drop = DropPath(drop_path)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False), gn(cout, groups))

    def forward(self, x):
        idt = x if self.down is None else self.down(x)
        out = F.relu(self.n1(self.conv1(x)), inplace=True)
        out = self.se(self.n2(self.conv2(out)))
        return F.relu(idt + self.drop(out), inplace=True)


class ResNet18Encoder3D(nn.Module):
    """3D ResNet-18 (layout compatible with MedicalNet conv weights). Output stride 32."""

    def __init__(self, in_ch=1, groups=8, drop_path=0.1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, 64, 7, 2, 3, bias=False)
        self.bn1 = gn(64, groups)
        self.maxpool = nn.MaxPool3d(3, 2, 1)
        widths, strides = [64, 128, 256, 512], [1, 2, 2, 2]
        n_blocks = 8
        dprs = [drop_path * i / (n_blocks - 1) for i in range(n_blocks)]
        cin, k = 64, 0
        for li, (w, s) in enumerate(zip(widths, strides), start=1):
            blocks = []
            for b in range(2):
                blocks.append(BasicBlock3D(cin, w, s if b == 0 else 1, groups, dprs[k]))
                cin, k = w, k + 1
            setattr(self, f"layer{li}", nn.Sequential(*blocks))
        self.out_channels = 512

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x)), inplace=True))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)  # (B, 512, S/32, S/32, S/32)

    def stem_and_early(self):
        """Parameters frozen during the first fine-tuning epochs."""
        return [self.conv1, self.bn1, self.layer1, self.layer2]


class LocalEncoder3D(nn.Module):
    """Small CNN for hippocampal patches. Output stride 16."""

    def __init__(self, in_ch=1, dim=256, groups=8):
        super().__init__()
        chans = [32, 64, 128, dim]
        layers, cin = [], in_ch
        for c in chans:
            layers += [
                nn.Conv3d(cin, c, 3, 1, 1, bias=False), gn(c, groups), nn.GELU(),
                nn.Conv3d(c, c, 3, 2, 1, bias=False), gn(c, groups), nn.GELU(),
            ]
            cin = c
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)  # (B, dim, P/16, P/16, P/16)


class FusionLayer(nn.Module):
    """Pre-norm transformer layer: self-attention over all tokens, then local->global cross-attention."""

    def __init__(self, dim, heads, mlp_ratio, dropout, use_cross):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.sa = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.use_cross = use_cross
        if use_cross:
            self.nq = nn.LayerNorm(dim)
            self.nkv = nn.LayerNorm(dim)
            self.ca = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x, g_slice: slice, l_slice: slice):
        h = self.n1(x)
        a, attn = self.sa(h, h, h, need_weights=True, average_attn_weights=True)
        x = x + a
        if self.use_cross and l_slice.stop > l_slice.start and g_slice.stop > g_slice.start:
            q = self.nq(x[:, l_slice])
            kv = self.nkv(x[:, g_slice])
            c, _ = self.ca(q, kv, kv, need_weights=False)
            x = torch.cat([x[:, :l_slice.start], x[:, l_slice] + c, x[:, l_slice.stop:]], dim=1)
        x = x + self.mlp(self.n2(x))
        return x, attn


class FiLM(nn.Module):
    """Clinical conditioning: fused = gamma * h + beta, initialised to identity."""

    def __init__(self, n_in, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(n_in, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
        self.gamma = nn.Linear(32, dim)
        self.beta = nn.Linear(32, dim)
        for lin in (self.gamma, self.beta):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, h, clin):
        e = self.mlp(clin)
        return (1 + self.gamma(e)) * h + self.beta(e)


# --------------------------------------------------------------------------- full model
class DSConvFormer(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        assert cfg.use_global or cfg.use_local, "need at least one stream"
        assert cfg.img_size % 32 == 0 and cfg.patch_size % 16 == 0
        self.cfg = cfg
        d = cfg.dim

        if cfg.use_global:
            self.global_enc = ResNet18Encoder3D(cfg.in_channels, cfg.gn_groups, cfg.drop_path)
            self.global_proj = nn.Conv3d(512, d, 1)
            n_g = (cfg.img_size // 32) ** 3
            self.global_pos = nn.Parameter(torch.zeros(1, n_g, d))
        if cfg.use_local:
            self.local_enc = LocalEncoder3D(cfg.in_channels, d, cfg.gn_groups)
            n_l = (cfg.patch_size // 16) ** 3
            self.local_pos = nn.Parameter(torch.zeros(1, n_l, d))
            n_sides = 3 if cfg.use_asymmetry else 2
            self.side_emb = nn.Parameter(torch.zeros(1, n_sides, 1, d))

        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.layers = nn.ModuleList([
            FusionLayer(d, cfg.heads, cfg.mlp_ratio, cfg.attn_dropout,
                        cfg.use_cross_attn and cfg.use_global and cfg.use_local)
            for _ in range(cfg.depth)
        ])
        self.norm = nn.LayerNorm(d)
        # gate over pooled global / local tokens (reported for interpretability)
        self.gate = nn.Linear(d, 2)

        self.film = FiLM(cfg.n_clinical, d) if cfg.use_clinical else None
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(),
                                  nn.Dropout(cfg.head_dropout), nn.Linear(64, 1))
        self.aux_head = nn.Linear(d, cfg.n_aux)

        for p in (self.cls,):
            nn.init.trunc_normal_(p, std=0.02)
        for name in ("global_pos", "local_pos", "side_emb"):
            if hasattr(self, name):
                nn.init.trunc_normal_(getattr(self, name), std=0.02)

        # feature maps kept for Grad-CAM only when store_features=True (saves memory in training)
        self.store_features = False
        self._feat = {}

    # ------------------------------------------------------------------
    def _tokens_global(self, x):
        f = self.global_enc(x)
        if self.store_features:
            self._feat["global"] = f
        t = self.global_proj(f).flatten(2).transpose(1, 2)  # (B, Ng, d)
        return t + self.global_pos

    def _tokens_local(self, left, right):
        # mirror the right hippocampus along the left-right axis (dim 2 = x in RAS arrays)
        right = torch.flip(right, dims=[2])
        b = left.shape[0]
        f = self.local_enc(torch.cat([left, right], 0))   # shared weights
        if self.store_features:
            self._feat["local"] = f
        t = f.flatten(2).transpose(1, 2) + self.local_pos  # (2B, Nl, d)
        tl, tr = t[:b], t[b:]
        parts = [tl, tr]
        if self.cfg.use_asymmetry:
            parts.append((tl - tr).abs())
        stacked = torch.stack(parts, 1) + self.side_emb     # (B, sides, Nl, d)
        return stacked.flatten(1, 2)

    def forward(self, image=None, left=None, right=None, clinical=None, return_attn=False):
        toks, n_g, n_l = [], 0, 0
        ref = image if image is not None else left
        b = ref.shape[0]
        if self.cfg.use_global:
            g = self._tokens_global(image)
            toks.append(g)
            n_g = g.shape[1]
        if self.cfg.use_local:
            l = self._tokens_local(left, right)
            toks.append(l)
            n_l = l.shape[1]
        x = torch.cat([self.cls.expand(b, -1, -1)] + toks, 1)
        g_slice = slice(1, 1 + n_g)
        l_slice = slice(1 + n_g, 1 + n_g + n_l)

        attns = []
        for layer in self.layers:
            x, a = layer(x, g_slice, l_slice)
            attns.append(a)
        x = self.norm(x)
        cls = x[:, 0]

        pooled = []
        if n_g:
            pooled.append(x[:, g_slice].mean(1))
        if n_l:
            pooled.append(x[:, l_slice].mean(1))
        if len(pooled) == 2:
            w = torch.softmax(self.gate(cls), -1)              # (B, 2): [global, local]
            h = cls + w[:, :1] * pooled[0] + w[:, 1:] * pooled[1]
        else:
            w = None
            h = cls + pooled[0]

        if self.film is not None and clinical is not None:
            h = self.film(h, clinical)

        out = {"logit": self.head(h).squeeze(-1), "aux": self.aux_head(h), "gate": w, "embedding": h}
        if return_attn:
            out["attn"] = attns
            out["slices"] = (g_slice, l_slice)
        return out

    # ------------------------------------------------------------------
    def param_groups(self, lr_enc, lr_fusion, lr_head, wd=1e-4, wd_transformer=5e-2):
        """Layer-wise learning rates: encoders < transformer < heads."""
        enc, fus, head = [], [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith(("global_enc", "local_enc", "global_proj")):
                enc.append(p)
            elif n.startswith(("layers", "cls", "global_pos", "local_pos", "side_emb", "norm", "gate")):
                fus.append(p)
            else:
                head.append(p)
        return [
            {"params": enc, "lr": lr_enc, "weight_decay": wd},
            {"params": fus, "lr": lr_fusion, "weight_decay": wd_transformer},
            {"params": head, "lr": lr_head, "weight_decay": wd},
        ]

    def set_early_frozen(self, frozen: bool):
        if not self.cfg.use_global:
            return
        for m in self.global_enc.stem_and_early():
            for p in m.parameters():
                p.requires_grad = not frozen

    def reset_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()


def load_medicalnet_weights(model: DSConvFormer, path: str) -> list[str]:
    """Load MedicalNet resnet_18 conv weights into the global encoder.

    MedicalNet uses BatchNorm, so only conv weights transfer (GroupNorm layers keep their init).
    Returns the list of loaded keys.
    """
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("state_dict", sd)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    own = model.global_enc.state_dict()
    loaded = {}
    for k, v in sd.items():
        if k in own and own[k].shape == v.shape and k.endswith("weight") and v.dim() == 5:
            loaded[k] = v
    own.update(loaded)
    model.global_enc.load_state_dict(own)
    return sorted(loaded)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    cfg = ModelConfig(img_size=64, patch_size=32)
    m = DSConvFormer(cfg)
    out = m(torch.randn(2, 1, 64, 64, 64), torch.randn(2, 1, 32, 32, 32),
            torch.randn(2, 1, 32, 32, 32), torch.randn(2, 4))
    print({k: (tuple(v.shape) if torch.is_tensor(v) else v) for k, v in out.items()})
    print(f"params: {count_params(DSConvFormer(ModelConfig())) / 1e6:.1f}M (full size)")
