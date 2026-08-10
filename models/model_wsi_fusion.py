"""
WSI fusion baseline models for COMPAYL workshop comparison.

All three models use the same SHIFT genomic backbone (SNN_Attn with VRM masking)
and only differ in how the WSI embedding is fused with the genomic CLS token.

BilinearFusion adapted from:
  PORPOISE — Chen et al. 2022 (https://github.com/mahmoodlab/PORPOISE)
Co-attention adapted from:
  MCAT — Chen et al. 2021 (https://github.com/mahmoodlab/MCAT)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model_genomic_attn import SNN_Attn


# ── Bilinear pooling (Kronecker-style) from SurvPath ─────────────────────────

class _BilinearPool(nn.Module):
    """
    Gated bilinear pooling block (PORPOISE-style).
    Computes outer-product of two gated feature vectors → compressed representation.
    """
    def __init__(self, dim1=128, dim2=128, mmhid=256, dropout=0.25):
        super().__init__()
        # gating pathway for modality 1
        self.h1 = nn.Sequential(nn.Linear(dim1, dim1), nn.ReLU())
        self.z1 = nn.Sequential(nn.Linear(dim1 + dim2, dim1))
        self.o1 = nn.Sequential(nn.Linear(dim1, dim1), nn.ReLU(), nn.Dropout(dropout))
        # gating pathway for modality 2
        self.h2 = nn.Sequential(nn.Linear(dim2, dim2), nn.ReLU())
        self.z2 = nn.Sequential(nn.Linear(dim1 + dim2, dim2))
        self.o2 = nn.Sequential(nn.Linear(dim2, dim2), nn.ReLU(), nn.Dropout(dropout))
        # outer-product encoder: (dim1+1)*(dim2+1) → mmhid
        self.drop = nn.Dropout(dropout)
        self.enc  = nn.Sequential(
            nn.Linear((dim1 + 1) * (dim2 + 1), 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, mmhid), nn.ReLU(), nn.Dropout(dropout),
        )

    def forward(self, v1, v2):
        cat = torch.cat([v1, v2], dim=1)
        o1 = self.o1(torch.sigmoid(self.z1(cat)) * self.h1(v1))
        o2 = self.o2(torch.sigmoid(self.z2(cat)) * self.h2(v2))
        # append constant 1 to each for bias term, then outer product
        one = torch.ones(o1.shape[0], 1, device=o1.device, dtype=o1.dtype)
        o1 = torch.cat([o1, one], dim=1)
        o2 = torch.cat([o2, one], dim=1)
        fused = self.drop(torch.bmm(o1.unsqueeze(2), o2.unsqueeze(1)).flatten(1))
        return self.enc(fused)


# ── Base wrapper that runs the SHIFT backbone and exposes _cls_repr ───────────

class _SHIFTBackbone(nn.Module):
    """
    Wraps SNN_Attn (SHIFT genomic encoder) and exposes the CLS token.
    WSI is NOT passed into the backbone — fusion is handled by the subclass.
    """
    # fc_layer output dim per model_size_omic (matches SNN_Attn.size_dict_omic)
    _SIZE = {'small': 256, 'big': 1024}

    def __init__(self, model_dict: dict, wsi_input_dim: int = 768, embd_dim: int = 128):
        super().__init__()
        backbone_dict = {k: v for k, v in model_dict.items()}
        backbone_dict['use_wsi'] = False
        backbone_dict['wsi_cross_attn'] = False
        self.backbone = SNN_Attn(**backbone_dict)
        self.wsi_input_dim = wsi_input_dim
        self.embd_dim = embd_dim
        # actual CLS dim after fc_layer (256 for 'small', 1024 for 'big')
        self.cls_dim = self._SIZE.get(model_dict.get('model_size_omic', 'small'), 256)
        self.bag_loss = model_dict.get('bag_loss', 'nll_surv')

    def relocate(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone.relocate()   # handles class_token (plain tensor → nn.Parameter on GPU)
        self.to(device)            # move remaining submodules (wsi_proj, classifier, etc.)

    def _genomic_cls(self, **kwargs):
        """Run backbone, ignore its output, return stored CLS repr."""
        genomic = kwargs.get('genomic_features')
        has_genomics = ~torch.isnan(genomic).all(dim=1)  # (B,) False when all-NaN
        kwargs_no_wsi = {k: v for k, v in kwargs.items() if k != 'wsi_features'}
        self.backbone(**kwargs_no_wsi)
        cls = self.backbone._cls_repr.clone()
        if not has_genomics.all():
            cls[~has_genomics] = 0.0  # WSI-only patients: zero CLS, let WSI drive fusion
        return cls  # (B, embd_dim)

    def _project_wsi(self, wsi, out_dim):
        """Per-patient WSI projection — patients with no WSI (zeros) get true zeros."""
        B = wsi.shape[0]
        has_wsi = wsi.abs().sum(dim=-1) > 0          # (B,) per-patient check
        wsi_emb = torch.zeros(B, out_dim, device=wsi.device, dtype=wsi.dtype)
        if has_wsi.any():
            wsi_emb[has_wsi] = self.wsi_proj(wsi[has_wsi])
        return wsi_emb                               # (B, out_dim)

    def _modality_masks(self, genomic, wsi):
        has_genomics = ~torch.isnan(genomic).all(dim=1)
        has_wsi = wsi.abs().sum(dim=-1) > 0
        return has_genomics, has_wsi

    def _mask_features(self, has_genomics, has_wsi, dtype):
        return torch.stack([has_genomics.to(dtype), has_wsi.to(dtype)], dim=1)

    def _survival_output(self, logits):
        if 'nll' in self.bag_loss:
            Y_hat = torch.topk(logits, 1, dim=1)[1]
            hazards = torch.sigmoid(logits)
            S = torch.cumprod(1 - hazards, dim=1)
            return hazards, S, Y_hat, None, None
        else:
            return logits.squeeze(), None, None, None, None


# ── 1. Concat fusion ──────────────────────────────────────────────────────────

class ConcatFusionSurv(_SHIFTBackbone):
    """
    SHIFT genomic encoder → CLS  +  WSI mean → linear projection
    Concat [CLS ‖ wsi_proj] → MLP → survival hazards.
    """
    def __init__(self, model_dict: dict, wsi_input_dim: int = 768):
        embd_dim = model_dict.get('embd_dim', 128)
        super().__init__(model_dict, wsi_input_dim, embd_dim)
        n_classes = model_dict.get('n_classes', 4)
        self.wsi_proj = nn.Sequential(
            nn.Linear(wsi_input_dim, self.cls_dim), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.cls_dim * 2, 256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, n_classes)
        )

    def forward(self, **kwargs):
        cls = self._genomic_cls(**kwargs)                        # (B, cls_dim)
        wsi = kwargs.get('wsi_features', torch.zeros(
            cls.shape[0], self.wsi_input_dim, device=cls.device, dtype=cls.dtype))
        wsi_emb = self._project_wsi(wsi, self.cls_dim)          # (B, cls_dim) — zeros for no-WSI
        fused = torch.cat([cls, wsi_emb], dim=1)
        logits = self.classifier(fused)
        return self._survival_output(logits)


# ── 1b. Genomic-only survival (unimodal control) ──────────────────────────────

class GenomicOnlySurv(_SHIFTBackbone):
    """
    SHIFT genomic encoder → CLS → MLP → survival hazards.
    Genomic branch of ConcatFusionSurv isolated as a unimodal control: same
    backbone and classifier depth/dropout as Concat's genomic half, no WSI
    pathway at all. Paired with WSIOnlySurv for a same-capacity, one-modality-
    at-a-time ablation of the Concat baseline.
    """
    def __init__(self, model_dict: dict, wsi_input_dim: int = 768):
        embd_dim = model_dict.get('embd_dim', 128)
        super().__init__(model_dict, wsi_input_dim, embd_dim)
        n_classes = model_dict.get('n_classes', 4)
        self.classifier = nn.Sequential(
            nn.Linear(self.cls_dim, 256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, n_classes)
        )

    def forward(self, **kwargs):
        cls = self._genomic_cls(**kwargs)                        # (B, cls_dim)
        logits = self.classifier(cls)
        return self._survival_output(logits)


# ── 2. Bilinear / Kronecker fusion ────────────────────────────────────────────

class BilinearFusionSurv(_SHIFTBackbone):
    """
    SHIFT genomic encoder → CLS  +  WSI mean → linear projection
    Gated bilinear (outer-product) fusion → survival.
    Adapted from PORPOISE (Chen et al. 2022).
    """
    def __init__(self, model_dict: dict, wsi_input_dim: int = 768):
        embd_dim = model_dict.get('embd_dim', 128)
        super().__init__(model_dict, wsi_input_dim, embd_dim)
        n_classes = model_dict.get('n_classes', 4)
        self.wsi_proj = nn.Sequential(
            nn.Linear(wsi_input_dim, self.cls_dim), nn.ReLU()
        )
        self.bilinear = _BilinearPool(dim1=self.cls_dim, dim2=self.cls_dim, mmhid=256)
        self.classifier = nn.Linear(256, n_classes)

    def forward(self, **kwargs):
        cls = self._genomic_cls(**kwargs)                        # (B, cls_dim)
        wsi = kwargs.get('wsi_features', torch.zeros(
            cls.shape[0], self.wsi_input_dim, device=cls.device, dtype=cls.dtype))
        wsi_emb = self._project_wsi(wsi, self.cls_dim)          # (B, cls_dim) — zeros for no-WSI
        fused = self.bilinear(cls, wsi_emb)
        logits = self.classifier(fused)
        return self._survival_output(logits)


# ── 3. Bidirectional co-attention (MCAT-style) ────────────────────────────────

class CoAttnFusionSurv(_SHIFTBackbone):
    """
    Bidirectional co-attention between genomic tokens and WSI token(s).
    Adapted for TITAN slide-level features (no patch bags needed).

    Genomic tokens (Q) attend to WSI token(s) (K/V)  → enriched genomic CLS
    WSI token(s) (Q) attend to genomic tokens (K/V)  → enriched WSI repr
    Concat enriched representations → MLP → survival.
    """
    def __init__(self, model_dict: dict, wsi_input_dim: int = 768, n_heads: int = 4):
        embd_dim = model_dict.get('embd_dim', 128)
        super().__init__(model_dict, wsi_input_dim, embd_dim)
        n_classes = model_dict.get('n_classes', 4)
        d = self.cls_dim

        self.wsi_proj = nn.Linear(wsi_input_dim, d)

        self.gen_to_wsi_attn = nn.MultiheadAttention(
            embed_dim=d, num_heads=n_heads, batch_first=True, dropout=0.1
        )
        self.wsi_to_gen_attn = nn.MultiheadAttention(
            embed_dim=d, num_heads=n_heads, batch_first=True, dropout=0.1
        )

        self.norm_gen = nn.LayerNorm(d)
        self.norm_wsi = nn.LayerNorm(d)

        self.classifier = nn.Sequential(
            nn.Linear(d * 2, 256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, n_classes)
        )

    def forward(self, **kwargs):
        cls = self._genomic_cls(**kwargs)                        # (B, cls_dim) — zeros for all-NaN
        wsi = kwargs.get('wsi_features', torch.zeros(
            cls.shape[0], self.wsi_input_dim, device=cls.device, dtype=cls.dtype))
        wsi_tok = self._project_wsi(wsi, self.cls_dim).unsqueeze(1)  # (B, 1, cls_dim)

        # CLS as query attending to WSI
        cls_q = cls.unsqueeze(1)                                 # (B, 1, embd_dim)
        gen_attended, _ = self.gen_to_wsi_attn(cls_q, wsi_tok, wsi_tok)
        gen_attended = self.norm_gen(gen_attended.squeeze(1) + cls)  # residual

        # WSI attending to CLS (single genomic summary token)
        wsi_attended, _ = self.wsi_to_gen_attn(wsi_tok, cls_q, cls_q)
        wsi_attended = self.norm_wsi(wsi_attended.squeeze(1) + wsi_tok.squeeze(1))  # residual

        fused = torch.cat([gen_attended, wsi_attended], dim=1)   # (B, 2*embd_dim)
        logits = self.classifier(fused)
        return self._survival_output(logits)

# ── 4. Mask-aware concat fusion ───────────────────────────────────────────────

class MaskAwareConcatFusionSurv(_SHIFTBackbone):
    """
    Concat baseline with explicit modality-presence indicators.
    Missing WSI still maps to a zero embedding, missing genomics still maps to a
    zero CLS, but the classifier also receives [has_genomics, has_wsi].
    """
    def __init__(self, model_dict: dict, wsi_input_dim: int = 768):
        embd_dim = model_dict.get('embd_dim', 128)
        super().__init__(model_dict, wsi_input_dim, embd_dim)
        n_classes = model_dict.get('n_classes', 4)
        self.wsi_proj = nn.Sequential(nn.Linear(wsi_input_dim, self.cls_dim), nn.ReLU())
        self.classifier = nn.Sequential(
            nn.Linear(self.cls_dim * 2 + 2, 256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, n_classes)
        )

    def forward(self, **kwargs):
        genomic = kwargs.get('genomic_features')
        cls = self._genomic_cls(**kwargs)
        wsi = kwargs.get('wsi_features', torch.zeros(
            cls.shape[0], self.wsi_input_dim, device=cls.device, dtype=cls.dtype))
        wsi_emb = self._project_wsi(wsi, self.cls_dim)
        has_genomics, has_wsi = self._modality_masks(genomic, wsi)
        masks = self._mask_features(has_genomics, has_wsi, cls.dtype)
        logits = self.classifier(torch.cat([cls, wsi_emb, masks], dim=1))
        return self._survival_output(logits)


# ── WSI-only survival (unimodal control, no genomic pathway) ──────────────────

class WSIOnlySurv(nn.Module):
    """
    TITAN embedding -> linear projection -> MLP -> survival hazards.
    Uses the same WSI projection + classifier shapes as ConcatFusionSurv's WSI
    branch, but never reads genomic_features -- a clean unimodal control with no
    genomic pathway, as opposed to MaskAwareConcatFusionSurv with genomics NaN'd out.
    """
    _SIZE = {'small': 256, 'big': 1024}

    def __init__(self, model_dict: dict, wsi_input_dim: int = 768):
        super().__init__()
        n_classes = model_dict.get('n_classes', 4)
        self.bag_loss = model_dict.get('bag_loss', 'nll_surv')
        cls_dim = self._SIZE.get(model_dict.get('model_size_omic', 'small'), 256)
        self.wsi_proj = nn.Sequential(nn.Linear(wsi_input_dim, cls_dim), nn.ReLU())
        self.classifier = nn.Sequential(
            nn.Linear(cls_dim, 256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, n_classes)
        )

    def relocate(self):
        self.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    def forward(self, **kwargs):
        wsi = kwargs['wsi_features']
        has_wsi = wsi.abs().sum(dim=-1) > 0          # (B,) per-patient check
        wsi_emb = torch.zeros(wsi.shape[0], self.wsi_proj[0].out_features,
                               device=wsi.device, dtype=wsi.dtype)
        if has_wsi.any():
            wsi_emb[has_wsi] = self.wsi_proj(wsi[has_wsi])
        logits = self.classifier(wsi_emb)
        if 'nll' in self.bag_loss:
            Y_hat = torch.topk(logits, 1, dim=1)[1]
            hazards = torch.sigmoid(logits)
            S = torch.cumprod(1 - hazards, dim=1)
            return hazards, S, Y_hat, None, None
        else:
            return logits.squeeze(), None, None, None, None


# ── 5. Mask-aware bilinear fusion with unimodal fallbacks ─────────────────────

class MaskAwareBilinearFusionSurv(_SHIFTBackbone):
    """
    Bilinear fusion when both modalities are present, with explicit genomic-only,
    WSI-only, and learned-default fallbacks for missing-modality cases.
    """
    def __init__(self, model_dict: dict, wsi_input_dim: int = 768):
        embd_dim = model_dict.get('embd_dim', 128)
        super().__init__(model_dict, wsi_input_dim, embd_dim)
        n_classes = model_dict.get('n_classes', 4)
        self.wsi_proj = nn.Sequential(nn.Linear(wsi_input_dim, self.cls_dim), nn.ReLU())
        self.bilinear = _BilinearPool(dim1=self.cls_dim, dim2=self.cls_dim, mmhid=256)
        self.fused_head = nn.Linear(256, n_classes)
        self.gen_head = nn.Linear(self.cls_dim, n_classes)
        self.wsi_head = nn.Linear(self.cls_dim, n_classes)
        self.default_logits = nn.Parameter(torch.zeros(n_classes))

    def forward(self, **kwargs):
        genomic = kwargs.get('genomic_features')
        cls = self._genomic_cls(**kwargs)
        wsi = kwargs.get('wsi_features', torch.zeros(
            cls.shape[0], self.wsi_input_dim, device=cls.device, dtype=cls.dtype))
        wsi_emb = self._project_wsi(wsi, self.cls_dim)
        has_genomics, has_wsi = self._modality_masks(genomic, wsi)

        logits = self.default_logits.unsqueeze(0).expand(cls.shape[0], -1).clone()
        both = has_genomics & has_wsi
        gen_only = has_genomics & ~has_wsi
        wsi_only = ~has_genomics & has_wsi
        if both.any():
            logits[both] = self.fused_head(self.bilinear(cls[both], wsi_emb[both]))
        if gen_only.any():
            logits[gen_only] = self.gen_head(cls[gen_only])
        if wsi_only.any():
            logits[wsi_only] = self.wsi_head(wsi_emb[wsi_only])
        return self._survival_output(logits)


# ── 6. Mask-aware bidirectional co-attention ──────────────────────────────────

class MaskAwareCoAttnFusionSurv(_SHIFTBackbone):
    """
    Co-attention baseline that skips attention branches whose source modality is
    absent and exposes modality-presence indicators to the survival head.
    """
    def __init__(self, model_dict: dict, wsi_input_dim: int = 768, n_heads: int = 4):
        embd_dim = model_dict.get('embd_dim', 128)
        super().__init__(model_dict, wsi_input_dim, embd_dim)
        n_classes = model_dict.get('n_classes', 4)
        d = self.cls_dim
        self.wsi_proj = nn.Linear(wsi_input_dim, d)
        self.gen_to_wsi_attn = nn.MultiheadAttention(embed_dim=d, num_heads=n_heads, batch_first=True, dropout=0.1)
        self.wsi_to_gen_attn = nn.MultiheadAttention(embed_dim=d, num_heads=n_heads, batch_first=True, dropout=0.1)
        self.norm_gen = nn.LayerNorm(d)
        self.norm_wsi = nn.LayerNorm(d)
        self.classifier = nn.Sequential(
            nn.Linear(d * 2 + 2, 256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, n_classes)
        )

    def forward(self, **kwargs):
        genomic = kwargs.get('genomic_features')
        cls = self._genomic_cls(**kwargs)
        wsi = kwargs.get('wsi_features', torch.zeros(
            cls.shape[0], self.wsi_input_dim, device=cls.device, dtype=cls.dtype))
        wsi_emb = self._project_wsi(wsi, self.cls_dim)
        has_genomics, has_wsi = self._modality_masks(genomic, wsi)

        cls_q = cls.unsqueeze(1)
        wsi_tok = wsi_emb.unsqueeze(1)
        gen_attended = cls.clone()
        wsi_attended = wsi_emb.clone()

        use_gen_to_wsi = has_genomics & has_wsi
        if use_gen_to_wsi.any():
            out, _ = self.gen_to_wsi_attn(cls_q[use_gen_to_wsi], wsi_tok[use_gen_to_wsi], wsi_tok[use_gen_to_wsi])
            gen_attended[use_gen_to_wsi] = self.norm_gen(out.squeeze(1) + cls[use_gen_to_wsi])

        use_wsi_to_gen = has_wsi & has_genomics
        if use_wsi_to_gen.any():
            out, _ = self.wsi_to_gen_attn(wsi_tok[use_wsi_to_gen], cls_q[use_wsi_to_gen], cls_q[use_wsi_to_gen])
            wsi_attended[use_wsi_to_gen] = self.norm_wsi(out.squeeze(1) + wsi_emb[use_wsi_to_gen])

        masks = self._mask_features(has_genomics, has_wsi, cls.dtype)
        fused = torch.cat([gen_attended, wsi_attended, masks], dim=1)
        logits = self.classifier(fused)
        return self._survival_output(logits)

