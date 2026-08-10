import torch
import torch.nn.functional as F
from torch import nn
from models.model_modules import SNN_Block
from utils.utils import init_max_weights, initialize_weights


############
# SHIFT Model
############

def generate_random_true_vector(shape, percentage, device):
    vector = torch.zeros(shape, dtype=torch.bool, device=device)
    size = shape[1]  # x.shape[1]
    # Convert percentages to actual counts
    count = int(percentage * size / 100)

    temp_vector = vector.clone()
    true_indices = torch.randperm(size, device=device)[:count]
    temp_vector[:, true_indices] = True
    return temp_vector


def generate_exact_k_mask(shape, device, max_frac: float = 1.0):
    """Exact-k masking: per sample, k ~ Uniform[0, floor(max_frac*d)].
    k=0 means no masking (fully observed).
    """
    batch_size, d = shape
    k_max = int(max_frac * d)
    if k_max == 0:
        return torch.zeros(shape, dtype=torch.bool, device=device)

    k_vals = torch.randint(0, k_max + 1, (batch_size,))

    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    for i in range(batch_size):
        k = k_vals[i].item()
        if k > 0:
            mask[i, torch.randperm(d, device=device)[:k]] = True
    return mask


def _build_prefix_mask(batch_size, n_prefix, has_wsi_for_token, wsi_token, device):
    """CLS is never masked; WSI token positions are masked for patients without real WSI."""
    cls_col = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
    if wsi_token is not None and n_prefix > 1:
        n_wsi = n_prefix - 1
        wsi_col = (~has_wsi_for_token).unsqueeze(1).expand(-1, n_wsi)  # True = mask when WSI absent
        return torch.cat([cls_col, wsi_col], dim=1)
    return cls_col


class SNN_Attn(nn.Module):
    def __init__(self, input_dim: int, model_size_omic: str='small', bag_loss = None, n_classes: int=4, enc_layers = 2,n_heads = 4, miss_rate = 0,apply_miss = False,embd_dim = 256, embedding_type='independent', mask_strategy: str = 'uniform', exact_k_max_frac: float = 1.0, dropout: float = 0.25, use_wsi: bool = False, wsi_input_dim: int = 768, wsi_n_tokens: int = 1, wsi_cross_attn: bool = False, wsi_n_context: int = 4, wsi_slide_pool: str = 'pre', wsi_mlp_proj: bool = False, **kwargs):
        super(SNN_Attn, self).__init__()
        self.n_classes = n_classes
        self.size_dict_omic = {'small': [256, 256,256], 'big': [1024, 256]}
        self.bag_loss = bag_loss
        self.enc_layers = enc_layers
        self.n_heads = n_heads
        self.miss_rate = miss_rate
        self.apply_miss = apply_miss
        self.mask_strategy = mask_strategy
        self.exact_k_max_frac = exact_k_max_frac
        self.embd_dim = embd_dim
        self.embedding_type = embedding_type
        self.input_dim = input_dim
        encoder_layer = nn.TransformerEncoderLayer(d_model=embd_dim, nhead=n_heads,batch_first=True)
        self.enc =nn.TransformerEncoder(encoder_layer, num_layers=enc_layers)
        self.class_token = torch.rand(1, embd_dim)

        hidden = self.size_dict_omic[model_size_omic]

        self.fc_layer = SNN_Block(dim1=embd_dim, dim2=hidden[0],dropout=dropout)

        ### Constructing Genomic Embeddings
        hidden = self.size_dict_omic[model_size_omic]
        if embedding_type == 'independent':
            # Original: one SNN per feature (most parameters)
            self.embedding=torch.nn.ModuleDict()
            for i in range(input_dim):
                self.embedding[str(i)] =  SNN_Block(dim1=1, dim2=embd_dim,dropout=dropout)
        elif embedding_type == 'shared':
            # Single shared SNN for all features (fewest parameters)
            self.shared_embedding = SNN_Block(dim1=1, dim2=embd_dim, dropout=dropout)
        elif embedding_type == 'shared_pos':
            # Shared SNN + learnable positional embedding per feature (FT-Transformer style)
            self.shared_embedding = SNN_Block(dim1=1, dim2=embd_dim, dropout=dropout)
            self.feature_pos_embedding = nn.Embedding(input_dim, embd_dim)
        else:
            raise ValueError(f"Unknown embedding_type: {embedding_type}. Use 'independent', 'shared', or 'shared_pos'")

        if 'nll' in self.bag_loss:
            self.classifier = nn.Linear(hidden[0], n_classes)
        else:
            self.classifier = nn.Linear(hidden[-1], 1)

        # WSI contrastive heads
        self.use_wsi = use_wsi
        self.wsi_n_tokens = wsi_n_tokens
        if use_wsi:
            self.wsi_proj  = nn.Linear(wsi_input_dim, embd_dim * wsi_n_tokens)
            proj_dim = embd_dim
            self.proj_gen = nn.Sequential(
                nn.Linear(hidden[0], hidden[0]),
                nn.GELU(),
                nn.Linear(hidden[0], proj_dim),
            )
            self.proj_wsi = nn.Sequential(
                nn.Linear(wsi_input_dim, hidden[0]),
                nn.GELU(),
                nn.Linear(hidden[0], proj_dim),
            )

        # Multi-context cross-attention — genomic tokens (Q) attend over
        # K projected TITAN context tokens (K/V) before the transformer encoder.
        self.wsi_cross_attn = wsi_cross_attn
        self.wsi_n_context  = wsi_n_context
        self.wsi_slide_pool = wsi_slide_pool  # 'pre': avg before proj; 'post_attn': cross-attn per slide then avg
        self.wsi_mlp_proj   = wsi_mlp_proj
        if wsi_cross_attn:
            ctx_out = wsi_n_context * embd_dim
            self.wsi_ctx_proj = (
                nn.Sequential(nn.Linear(wsi_input_dim, wsi_input_dim), nn.GELU(), nn.Linear(wsi_input_dim, ctx_out))
                if wsi_mlp_proj else nn.Linear(wsi_input_dim, ctx_out)
            )
            self.cross_attn_m3 = nn.MultiheadAttention(embd_dim, n_heads, batch_first=True, dropout=dropout)

        init_max_weights(self)

    def relocate(self):
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier = self.classifier.to(device)
        if self.embedding_type == 'independent':
            self.embedding = self.embedding.to(device)
        elif self.embedding_type == 'shared':
            self.shared_embedding = self.shared_embedding.to(device)
        elif self.embedding_type == 'shared_pos':
            self.shared_embedding = self.shared_embedding.to(device)
            self.feature_pos_embedding = self.feature_pos_embedding.to(device)
        self.enc = self.enc.to(device)
        self.class_token = nn.Parameter(self.class_token.to(device))
        self.fc_layer = self.fc_layer.to(device)
        if self.use_wsi:
            self.wsi_proj  = self.wsi_proj.to(device)
            self.proj_gen  = self.proj_gen.to(device)
            self.proj_wsi  = self.proj_wsi.to(device)
        if self.wsi_cross_attn:
            self.wsi_ctx_proj  = self.wsi_ctx_proj.to(device)
            self.cross_attn_m3 = self.cross_attn_m3.to(device)

    def forward(self, **kwargs):
        x = kwargs['genomic_features']
        batch_size = x.shape[0]
        nan_mask = torch.isnan(x)
        x = torch.nan_to_num(x, nan=0.0)
        has_genomics = ~nan_mask.all(dim=1)  # (B,) False when every genomic feature is NaN

        # In post_attn mode, wsi_features arrives as (B, N, 768).
        # Stash the per-slide tensor for the cross-attn block; replace wsi_features with
        # the slide mean so all other paths (token proj, recon) see (B, 768).
        if kwargs.get('wsi_features') is not None and kwargs['wsi_features'].dim() == 3:
            kwargs['_wsi_per_slide'] = kwargs['wsi_features']
            kwargs['wsi_features'] = kwargs['wsi_features'].mean(dim=1)

        # ── WSI token (optional) ──────────────────────────────────────────────
        wsi_token = None
        has_wsi_for_token = torch.zeros(batch_size, dtype=torch.bool, device=x.device)
        if self.use_wsi:
            wsi_features = kwargs.get('wsi_features', None)
            if wsi_features is not None:
                has_wsi_for_token = wsi_features.abs().sum(dim=-1) > 0  # (B,)
                wsi_token = self.wsi_proj(wsi_features).view(batch_size, self.wsi_n_tokens, self.embd_dim)  # (B, wsi_n_tokens, embd_dim)

        # ── Step 1: feature embeddings ────────────────────────────────────────
        if self.embedding_type == 'independent':
            embd = torch.zeros((batch_size, x.shape[1], self.embd_dim), device=x.device)
            for k in range(x.shape[1]):
                embd[:, k, :] = self.embedding[str(k)](x[:, k].unsqueeze(1))

        elif self.embedding_type == 'shared':
            embd = torch.zeros((batch_size, x.shape[1], self.embd_dim), device=x.device)
            for k in range(x.shape[1]):
                embd[:, k, :] = self.shared_embedding(x[:, k].unsqueeze(1))

        elif self.embedding_type == 'shared_pos':
            embd = torch.zeros((batch_size, x.shape[1], self.embd_dim), device=x.device)
            feature_ids = torch.arange(x.shape[1], device=x.device)
            pos_embd = self.feature_pos_embedding(feature_ids)  # (num_features, embd_dim)
            for k in range(x.shape[1]):
                embd[:, k, :] = self.shared_embedding(x[:, k].unsqueeze(1)) + pos_embd[k]

        # ── Cross-attention enrichment of genomic tokens ──────────────────────
        # Genomic tokens (Q) attend over K TITAN context vectors (K/V).
        # Runs before the transformer encoder so enriched tokens enter self-attention.
        # Skipped when WSI is absent (all-zero vector from dataset loader).
        # Per-slide mode: each slide is a separate context token; key_padding_mask
        # blocks padded (zero) slide slots in the cross-attention.
        if self.wsi_cross_attn:
            wsi_f = kwargs.get('wsi_features', None)
            if wsi_f is not None:
                per_slide = kwargs.get('_wsi_per_slide', None)
                if per_slide is not None and self.wsi_slide_pool == 'post_attn':
                    # per_slide: (B, N_slides, 768) — run cross-attn per slide, average enriched embd
                    n_slides = per_slide.shape[1]
                    has_wsi_m3 = (wsi_f.abs().sum(dim=1) > 0) & has_genomics  # (B,) from mean
                    if has_wsi_m3.any():
                        enriched_sum = torch.zeros_like(embd)
                        slide_counts = torch.zeros(batch_size, 1, 1, device=embd.device)
                        for s in range(n_slides):
                            slide_s = per_slide[:, s, :]  # (B, 768)
                            valid = slide_s.abs().sum(dim=1) > 0  # non-padded slides
                            if not valid.any():
                                continue
                            ctx_s = self.wsi_ctx_proj(slide_s)                        # (B, n_ctx*embd)
                            ctx_s = ctx_s.view(batch_size, self.wsi_n_context, self.embd_dim)
                            enriched_s, _ = self.cross_attn_m3(query=embd, key=ctx_s, value=ctx_s)
                            v_mask = (valid & has_wsi_m3).view(batch_size, 1, 1)
                            enriched_sum = enriched_sum + torch.where(v_mask.expand_as(enriched_s), enriched_s, torch.zeros_like(enriched_s))
                            slide_counts = slide_counts + v_mask.float()
                        slide_counts = slide_counts.clamp(min=1)
                        embd_enriched = enriched_sum / slide_counts
                        mask_3d = has_wsi_m3.view(batch_size, 1, 1)
                        embd = torch.where(mask_3d.expand_as(embd), embd_enriched, embd)
                else:
                    # Default pre-avg path: wsi_f is (B, 768)
                    has_wsi_m3 = (wsi_f.abs().sum(dim=1) > 0) & has_genomics  # (B,)
                    if has_wsi_m3.any():
                        ctx = self.wsi_ctx_proj(wsi_f)             # (B, n_ctx*embd)
                        ctx = ctx.view(batch_size, self.wsi_n_context, self.embd_dim)
                        embd_enriched, _ = self.cross_attn_m3(query=embd, key=ctx, value=ctx)
                        mask_3d = has_wsi_m3.view(batch_size, 1, 1)
                        embd = torch.where(mask_3d.expand_as(embd), embd_enriched, embd)

        # ── Step 2: prepend class token (and WSI token if available) ──────────
        class_token_expanded = self.class_token.repeat(batch_size, 1, 1)
        if wsi_token is not None:
            embd = torch.cat((class_token_expanded, wsi_token, embd), dim=1)
        else:
            embd = torch.cat((class_token_expanded, embd), dim=1)

        # ── Step 3: Transformer encoder ───────────────────────────────────────
        # Extra prefix tokens (cls + optional wsi_n_tokens): never masked
        n_prefix = 1 + self.wsi_n_tokens if wsi_token is not None else 1

        if self.apply_miss and self.training:
            mask_override = kwargs.get('mask_override', None)
            if mask_override is not None:
                mask_pos = mask_override.to(x.device).bool()
            elif self.mask_strategy == 'exact_k':
                mask_pos = generate_exact_k_mask(x.shape, device=x.device, max_frac=self.exact_k_max_frac)
            else:
                mask_pos = generate_random_true_vector(x.shape, self.miss_rate, device=x.device)
            for i in range(batch_size):
                if nan_mask[i].any():
                    mask_pos[i] = mask_pos[i] | nan_mask[i]
            assert mask_pos.dtype == torch.bool

            prefix_mask = _build_prefix_mask(batch_size, n_prefix, has_wsi_for_token, wsi_token, x.device)
            mask_pos = torch.cat((prefix_mask, mask_pos), dim=1)
            assert mask_pos.dtype == torch.bool
            enc_out = self.enc(embd, src_key_padding_mask=mask_pos)
        elif nan_mask.any() or (~has_wsi_for_token).any():
            mask_pos = nan_mask.clone()
            prefix_mask = _build_prefix_mask(batch_size, n_prefix, has_wsi_for_token, wsi_token, x.device)
            mask_pos = torch.cat((prefix_mask, mask_pos), dim=1)
            enc_out = self.enc(embd, src_key_padding_mask=mask_pos)
        else:
            enc_out = self.enc(embd)

        enc_out = self.fc_layer(enc_out)
        self._cls_repr = enc_out[:, 0, :]

        # ── Contrastive projection heads ───────────────────────────────────────
        contrastive = None
        if self.use_wsi:
            z_gen = F.normalize(self.proj_gen(enc_out[:, 0, :]), dim=-1)
            wsi_feat = kwargs.get('wsi_features', None)
            if wsi_feat is not None:
                has_wsi = wsi_feat.abs().sum(dim=1) > 0
                z_wsi = torch.zeros_like(z_gen)
                if has_wsi.any():
                    z_wsi[has_wsi] = F.normalize(self.proj_wsi(wsi_feat[has_wsi]), dim=-1)
            else:
                has_wsi = torch.zeros(batch_size, dtype=torch.bool, device=enc_out.device)
                z_wsi = torch.zeros_like(z_gen)
            contrastive = (z_gen, z_wsi, has_wsi, has_genomics)

        if 'nll' in self.bag_loss:
            logits = self.classifier(enc_out[:, 0, :])
            Y_hat = torch.topk(logits, 1, dim=1)[1]
            hazards = torch.sigmoid(logits)
            S = torch.cumprod(1 - hazards, dim=1)
            return hazards, S, Y_hat, None, contrastive
        else:
            risk = self.classifier(enc_out[:, 0, :]).squeeze()
            return risk, None, None, None, contrastive







