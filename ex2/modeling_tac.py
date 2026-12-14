"""EX2: layer-aware prototype prompts plus a detached photo history bank."""

import torch
from torch import nn
from torch.nn import functional as F

from .clip import clip
from .clip.simple_tokenizer import SimpleTokenizer
from .prompt_generator import PrototypePromptGenerator

_tokenizer = SimpleTokenizer()


def configure_trainable_parameters(model):
    """Freeze CLIP and enable base prompts plus the entire prototype generators."""
    prefixes = ("prompt_learner.", "proto_to_photo.", "proto_to_sketch.")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def load_clip_to_cpu(cfg, zero_shot_model=False):
    backbone_name = cfg.backbone
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    if not zero_shot_model:
        design_details = {"trainer": 'HiCroPL',
                          "vision_depth": cfg.PROMPT_DEPTH,
                          "language_depth": cfg.PROMPT_DEPTH,
                          "vision_ctx": cfg.INDEPENDENT_N_CTX,
                          "language_ctx": cfg.INDEPENDENT_N_CTX,
                          "memory_prompt_clusters": getattr(cfg, "memory_prompt_clusters", 0),
                          "proto_prompt_count": getattr(cfg, "proto_prompt_count",
                                                        getattr(cfg, "memory_prompt_clusters", 0))}
        model = clip.build_model(state_dict or model.state_dict(), design_details)
    else:
        # Return original CLIP model for generating frozen VL features
        design_details = {"trainer": 'IVLP',
                          "vision_depth": 0,
                          "language_depth": 0, "vision_ctx": 0,
                          "language_ctx": 0,
                          "memory_prompt_clusters": 0}
        model = clip.build_model(state_dict or model.state_dict(), design_details)
        return model
    return model





class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, cross_prompts_text_deeper):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        combined = [x, cross_prompts_text_deeper]
        outputs = self.transformer(combined)
        x = outputs[0]
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class IndependentPromptLearner(nn.Module):
    """
    独立的提示学习器，每个模态独立学习提示，不包含跨模态交互
    """
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        # Make sure Language depth >= 1
        assert cfg.PROMPT_DEPTH >= 1, "In Independent prompting, Language prompt depth should be >=1" \
                                                        "\nPlease use VPT trainer if you want to learn only vision " \
                                                        "branch  "
        n_ctx = cfg.INDEPENDENT_N_CTX
        ctx_init = cfg.TEXT_CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        vis_dim = clip_model.visual.output_dim
        v_dim = clip_model.visual.conv1.out_channels
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = clip_imsize
        self.prompts_depth = cfg.PROMPT_DEPTH
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        print(f"EX2: independent base prompts with layer-aware prototype prompts")

        ######## 文本模态独立提示初始化 ########
        if ctx_init and (n_ctx) <= 4:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = n_ctx
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            # random initialization
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
        print(f'Initial text context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")
        self.ctx = nn.Parameter(ctx_vectors)
        # create deeper prompts by nn.ParameterList
        prompts_text = nn.ParameterList([self.ctx] + [nn.Parameter(torch.empty(n_ctx, ctx_dim, dtype=dtype)) for _ in range(self.prompts_depth - 1)])
        for single_para in prompts_text[1:]:
            nn.init.normal_(single_para, std=0.02)
        self.prompts_text = prompts_text
        ######## 文本模态独立提示初始化结束 ########

        ######## 视觉模态独立提示初始化 ########
        # Photo prompts
        visual_vectors_photo = torch.empty(n_ctx, v_dim, dtype=dtype)
        nn.init.normal_(visual_vectors_photo, std=0.02)
        prompts_photo = nn.ParameterList([nn.Parameter(visual_vectors_photo.clone()) for _ in range(self.prompts_depth)])
        self.prompts_photo = prompts_photo

        # Sketch prompts
        visual_vectors_sketch = torch.empty(n_ctx, v_dim, dtype=dtype)
        nn.init.normal_(visual_vectors_sketch, std=0.02)
        prompts_sketch = nn.ParameterList([nn.Parameter(visual_vectors_sketch.clone()) for _ in range(self.prompts_depth)])
        self.prompts_sketch = prompts_sketch
        ######## 视觉模态独立提示初始化结束 ########


        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames] # construct the text, a photo of a <class>.

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn): [n_cls, 77]
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)  # [n_cls, n_tkn, n_dim]

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor, [n_cls, 77]
        self.name_lens = name_lens


    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # dim0 is either batch_size (during training) or n_cls (during testing)
        # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
        # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
        # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,  # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )
        return prompts

    def forward(self, extra_photo_ctx=None, extra_sketch_ctx=None):
        """
        前向传播：返回独立提示，可额外拼接来自记忆库的视觉提示 token
        """
        # first layer text token
        ctx = self.prompts_text[0]
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)  # [n_cls, n_ctx, ctx_dim]
        prefix = self.token_prefix
        suffix = self.token_suffix
        # construct first layer text input
        text_input = self.construct_prompts(ctx, prefix, suffix)  # [n_cls, 77, ctx_dim]

        # extract deeper prompts (excluding the first layer which is already in text_input)
        # 所有提示都是独立的，直接返回，不进行任何跨模态映射
        prompts_text_deeper = self.prompts_text[1:] if len(self.prompts_text) > 1 else []

        def combine(base_prompts, extra):
            if extra is None:
                return list(base_prompts)
            if extra.dim() != 3 or extra.shape[0] != self.prompts_depth:
                raise ValueError("Expected per-layer prototype prompts [L, M, D]")
            return [torch.cat([base, extra[i].to(device=base.device, dtype=base.dtype)], dim=0)
                    for i, base in enumerate(base_prompts)]

        photo = combine(self.prompts_photo, extra_photo_ctx)
        sketch = combine(self.prompts_sketch, extra_sketch_ctx)
        return text_input, photo[0], sketch[0], prompts_text_deeper, photo[1:], sketch[1:]



class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.cfg = cfg

        self.prompt_learner = IndependentPromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

        feature_dim = clip_model.visual.output_dim
        self.feature_dim = feature_dim

        self.current_photo_capacity = 2 * int(getattr(cfg, "batch_size", 64))
        self.photo_queue_size = int(getattr(cfg, "photo_queue_size", 128))
        if self.current_photo_capacity <= 0 or self.photo_queue_size < self.current_photo_capacity:
            raise ValueError("photo_queue_size must be at least 2 * batch_size")
        self.photo_queue_warmup_epochs = int(getattr(cfg, "photo_queue_warmup_epochs", 0))
        if self.photo_queue_warmup_epochs < 0:
            raise ValueError("photo_queue_warmup_epochs cannot be negative")
        self.register_buffer("photo_queue_features", torch.zeros(self.photo_queue_size, feature_dim))
        self.register_buffer("photo_queue_labels", torch.full((self.photo_queue_size,), -1, dtype=torch.long))
        self.register_buffer("photo_queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("photo_queue_full", torch.zeros(1, dtype=torch.bool))

        self.memory_prompt_clusters = int(getattr(cfg, "memory_prompt_clusters", 0))
        if self.memory_prompt_clusters < 0:
            raise ValueError("memory_prompt_clusters cannot be negative")
        self.proto_prompt_count = getattr(cfg, "proto_prompt_count", self.memory_prompt_clusters)
        if (isinstance(self.proto_prompt_count, bool) or not isinstance(self.proto_prompt_count, int)
                or self.proto_prompt_count < 0
                or (self.memory_prompt_clusters > 0 and self.proto_prompt_count == 0)):
            raise ValueError("proto_prompt_count must be a positive integer when clustering is enabled")
        if (self.memory_prompt_clusters > 0 and getattr(cfg, 'proto_prompt_mode', 'attention_layer') == 'linear'
                and self.proto_prompt_count != self.memory_prompt_clusters):
            raise ValueError("linear mode requires proto_prompt_count == memory_prompt_clusters")
        effective_count = self.proto_prompt_count if self.memory_prompt_clusters else 0
        if self.image_encoder.proto_prompt_ctx != effective_count:
            raise ValueError("CLIP visual prompt slots do not match proto_prompt_count")
        self.proto_to_photo = None
        self.proto_to_sketch = None
        if self.memory_prompt_clusters:
            generator_args = dict(
                center_dim=feature_dim,
                prompt_dim=clip_model.visual.conv1.out_channels,
                num_prompts=self.proto_prompt_count,
                num_layers=cfg.PROMPT_DEPTH,
                num_heads=getattr(cfg, "proto_attention_heads", 8),
                mode=getattr(cfg, "proto_prompt_mode", "attention_layer"),
            )
            self.proto_to_photo = PrototypePromptGenerator(**generator_args).to(dtype=self.dtype)
            self.proto_to_sketch = PrototypePromptGenerator(**generator_args).to(dtype=self.dtype)

    @torch.no_grad()
    def enqueue_photo_features(self, photo_features, photo_labels):
        """Store detached pre-update embeddings after the optimizer step."""
        if photo_features is None or photo_features.numel() == 0:
            return
        if (photo_features.ndim != 2 or photo_features.shape[1] != self.feature_dim
                or photo_labels is None or photo_labels.numel() != len(photo_features)):
            raise ValueError("Invalid photo queue features or labels")
        feats = F.normalize(photo_features.detach().float(), dim=-1).to(self.photo_queue_features)
        labels = photo_labels.detach().reshape(-1).to(self.photo_queue_labels)
        capacity = self.photo_queue_size
        if len(feats) >= capacity:
            self.photo_queue_features.copy_(feats[-capacity:])
            self.photo_queue_labels.copy_(labels[-capacity:])
            self.photo_queue_ptr.zero_()
            self.photo_queue_full.fill_(True)
            return
        ptr = int(self.photo_queue_ptr.item())
        first = min(len(feats), capacity - ptr)
        self.photo_queue_features[ptr:ptr + first].copy_(feats[:first])
        self.photo_queue_labels[ptr:ptr + first].copy_(labels[:first])
        if first < len(feats):
            self.photo_queue_features[:len(feats) - first].copy_(feats[first:])
            self.photo_queue_labels[:len(feats) - first].copy_(labels[first:])
        if ptr + len(feats) >= capacity:
            self.photo_queue_full.fill_(True)
        self.photo_queue_ptr.fill_((ptr + len(feats)) % capacity)

    @torch.no_grad()
    def get_photo_queue_length(self):
        return self.photo_queue_size if bool(self.photo_queue_full.item()) else int(self.photo_queue_ptr.item())

    @torch.no_grad()
    def _get_recent_photo_history(self, num_samples, device=None, dtype=None):
        take = min(num_samples, self.get_photo_queue_length())
        if take <= 0:
            return None, None
        ptr = int(self.photo_queue_ptr.item())
        indices = (torch.arange(take, device=self.photo_queue_features.device) + ptr - take) % self.photo_queue_size
        # Advanced indexing returns an independent snapshot of the ring buffer.
        features = self.photo_queue_features[indices]
        labels = self.photo_queue_labels[indices]
        return features.to(device=device, dtype=dtype), labels.to(device=device)

    def build_photo_bank(self, current_photo_features, current_photo_labels, use_history=True, *, epoch=1):
        """Keep every current photo; equal configured capacity never reads history."""
        count = len(current_photo_features)
        if count > self.current_photo_capacity or current_photo_labels.numel() != count:
            raise ValueError("Current photo count exceeds the configured batch capacity or labels mismatch")
        history_enabled = (use_history and self.photo_queue_size > self.current_photo_capacity
                           and epoch > self.photo_queue_warmup_epochs)
        if not history_enabled:
            return current_photo_features, current_photo_labels
        history, labels = self._get_recent_photo_history(
            self.photo_queue_size - count, device=current_photo_features.device,
            dtype=current_photo_features.dtype)
        if history is None:
            return current_photo_features, current_photo_labels
        return (torch.cat([history, current_photo_features], dim=0),
                torch.cat([labels, current_photo_labels], dim=0))

    @torch.no_grad()
    def _cluster_features(self, features, k, iters: int = 100):
        if features is None or features.numel() == 0 or k <= 0:
            return None

        feats = F.normalize(features.detach(), dim=-1)
        k = min(k, feats.shape[0])
        if k == 0:
            return None

        # Training keeps the original random initialization. Evaluation uses a
        # local generator so both domains/batches receive the same prototypes.
        generator = None
        if not self.training:
            generator = torch.Generator(device=feats.device).manual_seed(0)
        indices = torch.randperm(feats.shape[0], device=feats.device, generator=generator)[:k]
        centers = feats[indices]

        for _ in range(max(1, iters)):
            distances = 1 - torch.matmul(feats, centers.t())
            assignments = torch.argmin(distances, dim=1)

            new_centers = []
            for cid in range(k):
                mask = assignments == cid
                if mask.any():
                    new_centers.append(feats[mask].mean(dim=0))
                else:
                    new_centers.append(centers[cid])
            centers = torch.stack(new_centers, dim=0)
            centers = F.normalize(centers, dim=-1)

        return centers

    def _build_text_prompt_tokens(self, text_features):
        if self.memory_prompt_clusters <= 0:
            return None, None

        prototypes = self._cluster_features(text_features, self.memory_prompt_clusters, iters=100)
        if prototypes is None:
            raise ValueError("Cannot generate prototype prompts from empty class features")
        # Clustering is detached; attention/query/layer parameters remain trainable.
        return self.proto_to_photo(prototypes), self.proto_to_sketch(prototypes)

    def _compute_text_features(self):
        text_input, _, _, cross_prompts_text_deeper, _, _ = self.prompt_learner()
        return self.text_encoder(text_input, self.tokenized_prompts, cross_prompts_text_deeper)

    def _prepare_visual_prompts(self, text_features):
        extra_photo_ctx, extra_sketch_ctx = self._build_text_prompt_tokens(text_features)
        _, photo_ctx, sketch_ctx, _, cross_prompts_photo_deeper, cross_prompts_sketch_deeper = self.prompt_learner(
            extra_photo_ctx, extra_sketch_ctx
        )
        return photo_ctx, sketch_ctx, cross_prompts_photo_deeper, cross_prompts_sketch_deeper

   

    def encode_s_p(self, img, domain):
        text_features = self._compute_text_features()
        photo_ctx, sketch_ctx, cross_prompts_photo_deeper, cross_prompts_sketch_deeper = self._prepare_visual_prompts(
            text_features
        )
        if domain == 0:
            img_features = self.image_encoder(img.type(self.dtype), photo_ctx, cross_prompts_photo_deeper)
        else:
            img_features = self.image_encoder(img.type(self.dtype), sketch_ctx, cross_prompts_sketch_deeper)
        img_features = F.normalize(img_features, dim=-1)
        return img_features

    def forward(self, sketch, pos_photo, neg_photo, labels=None, neg_labels=None):
        text_features = self._compute_text_features()
        photo_ctx, sketch_ctx, cross_prompts_photo_deeper, cross_prompts_sketch_deeper = self._prepare_visual_prompts(
            text_features
        )

        pos_photo_features = self.image_encoder(pos_photo.type(self.dtype), photo_ctx, cross_prompts_photo_deeper)
        sketch_features = self.image_encoder(sketch.type(self.dtype), sketch_ctx, cross_prompts_sketch_deeper)
        neg_photo_features = self.image_encoder(neg_photo.type(self.dtype), photo_ctx, cross_prompts_photo_deeper)

        pos_photo_features = pos_photo_features / pos_photo_features.norm(dim=-1, keepdim=True)
        neg_photo_features = neg_photo_features / neg_photo_features.norm(dim=-1, keepdim=True)
        sketch_features = sketch_features / sketch_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features, sketch_features, pos_photo_features, neg_photo_features


