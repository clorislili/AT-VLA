import math
import os
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_dpmsolver_multistep import DPMSolverMultistepScheduler
from PIL import Image
from torch import nn
from torch.cuda.amp import autocast
from torch.nn import CrossEntropyLoss
from transformers import Dinov2Model, GenerationConfig
from transformers.modeling_outputs import ModelOutput
from transformers.modeling_utils import PreTrainedModel
from transformers.trainer_callback import TrainerCallback
from transformers.utils import logging

from internvl_chat.internvl.conversation import get_conv_template
from internvl_chat.internvl.model.depth_encoder import (
    CrossAttention,
    DP3Encoder,
    DualCrossAttention,
    MultiStagePointNetEncoder,
)
from internvl_chat.internvl.model.internlm2.modeling_internlm2 import InternLM2RMSNorm
from internvl_chat.internvl.model.internvl_chat.modeling_intern_vit import InternVisionModel
from internvl_chat.internvl.model.internvl_chat.modeling_internvl_chat import version_cmp
from internvl_chat.internvl.model.siglip.configuration_siglip import SiglipConfig
from internvl_chat.internvl.model.siglip.modeling_siglip import SiglipModel
from internvl_chat.internvl.train.constants import IMAGENET_MEAN, IMAGENET_STD, SIGLIP_MEAN, SIGLIP_STD

from .configuration_pi0 import Pi0ModelConfig
from .layers import Attention, Mlp, NestedTensorBlock as Block
from .modeling_action_expert import ActionExpertModel
from .modeling_internlm2_pi0 import InternLM2ForCausalLMPi0
from .modeling_latent_action_expert import LatentActionExpertModel
from .tactile_ijepa_vit import VisionTransformer

logger = logging.get_logger(__name__)


@dataclass
class ActionModelOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    labels: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None

class GTSavingCallback(TrainerCallback):
    """TrainerCallback that syncs GT-saving counters with training state."""

    def __init__(self, model):
        self.model = model

    def on_train_begin(self, args, state, control, **kwargs):
        """Initialize when training starts."""
        print(f"GT saving enabled. Output directory: {self.model.gt_save_dir}")
        print(f"At most {self.model.max_batches_per_epoch} batches per epoch will be saved.")

    def on_epoch_begin(self, args, state, control, **kwargs):
        """Update epoch index at the start of each epoch."""
        if hasattr(self.model, "current_epoch"):
            self.model.current_epoch = int(state.epoch)
            self.model.current_batch_idx = 0  # reset batch counter for this epoch

            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(f"Starting epoch {state.epoch}")

    def on_step_begin(self, args, state, control, **kwargs):
        """Update per-step batch index for GT naming."""
        if hasattr(self.model, "current_batch_idx") and hasattr(self.model, "global_step"):
            train_dataloader = kwargs.get("train_dataloader")
            if train_dataloader is not None:
                steps_per_epoch = len(train_dataloader)
                self.model.current_batch_idx = state.global_step % steps_per_epoch
            else:
                self.model.current_batch_idx += 1

            self.model.global_step = state.global_step

    def on_epoch_end(self, args, state, control, **kwargs):
        """Log how many batches were saved at epoch end."""
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            actual_saved = min(self.model.current_batch_idx + 1, self.model.max_batches_per_epoch)
            print(f"Epoch {state.epoch} finished. Saved GT for {actual_saved} batch(es).")

    def on_save(self, args, state, control, **kwargs):
        """Hook when the trainer saves a checkpoint."""
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(f"Checkpoint saved. global_step={state.global_step}")


def safe_tensor_to_numpy(tensor):
    """Convert a tensor to a NumPy array, casting bfloat16 to float32 first."""

    if tensor is None:
        return None

    tensor_cpu = tensor.detach().cpu()

    if tensor_cpu.dtype == torch.bfloat16:
        tensor_cpu = tensor_cpu.to(torch.float32)

    return tensor_cpu.numpy()

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256, dtype=torch.bfloat16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.dtype = dtype

    def timestep_embedding(self, t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(self.dtype)

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class FinalLayer(nn.Module):
    """
    The final layer of RDT.
    """

    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = InternLM2RMSNorm(hidden_size)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.ffn_final = Mlp(
            in_features=hidden_size,
            hidden_features=hidden_size,
            out_features=out_channels,
            act_layer=approx_gelu,
            drop=0,
        )

    def forward(self, x):
        x = self.norm_final(x)
        x = self.ffn_final(x)
        return x
    
class Marker_encoder(nn.Module):
    def __init__(self, in_dim=2, d_model=768, hidden=256, H=26, W=14, groups=4, tokens_per_group=8):
        super().__init__()
        self.groups = groups
        self.H = H
        self.W = W
        self.tokens_per_group = tokens_per_group

        # Per spatial location: 2 channels -> d_model (768)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_model),
        )
        # Pool H*W spatial tokens per group down to `tokens_per_group` learnable tokens
        self.reduce = nn.Linear(H * W, tokens_per_group)

    def forward(self, x):
        x = x.unsqueeze(0)
        # x: [B, G, H, W, in_dim] e.g. [B, 4, 26, 14, 2]
        B = x.shape[0]
        G, H, W = self.groups, self.H, self.W
        T = H * W  # e.g. 364

        x = x.view(B, G, T, 2)  # [B, 4, 364, 2]
        x = self.mlp(x)  # [B, 4, 364, 768]
        x = x.transpose(2, 3)  # [B, 4, 768, 364]
        x = self.reduce(x)  # [B, 4, 768, 8]
        x = x.transpose(2, 3).contiguous()  # [B, 4, 8, 768]
        x = x.view(B, G * self.tokens_per_group, -1)  # [B, 32, 768]
        return x

class Pi0Model(PreTrainedModel):
    config_class = Pi0ModelConfig
    main_input_name = "pixel_values"
    base_model_prefix = "language_model"
    _no_split_modules = [
        "InternVisionModel",
        "InternLM2DecoderLayerPi0",
        "ActionExertDecoderLayer",
    ]
    _supports_flash_attn_2 = True
    def __init__(
        self,
        config: Pi0ModelConfig,
        vision_model=None,
        language_model=None,
        siglip=None,
        action_model=None,
        torch_dtype=torch.bfloat16,
        in_compile: bool = False,
        fast_slow=None,
        use_tactile=None,
    ):
        super().__init__(config)

        self.current_epoch = 0
        self.current_batch_idx = 0
        self.global_step = 0
        self.save_gt_data = getattr(config, "save_gt_data", False)  # from config; default False
        self.gt_save_dir = getattr(config, "gt_save_dir", None)
        self.max_batches_per_epoch = getattr(config, "max_batches_per_epoch", 50)
        self.gt_save_format = getattr(config, "gt_save_format", "pt")  # "npz", "pt", "json"

        assert version_cmp(transformers.__version__, "4.37.0", "ge")
        # ORCA.INFO: force to torch float16 for compileTrue
        self.in_compile = in_compile
        if in_compile:
            torch_dtype = torch.float16
        image_size = config.force_image_size or config.vision_config.image_size
        patch_size = config.vision_config.patch_size
        self.patch_size = patch_size
        self.select_layer = config.select_layer
        self.template = config.template
        self.num_image_token = int((image_size // patch_size) ** 2 * (config.downsample_ratio**2))
        self.downsample_ratio = config.downsample_ratio
        self.siglip_down_sample_ratio = config.siglip_down_sample_ratio
        self.ps_version = config.ps_version
        self.llm_arch_name = config.llm_config.architectures[0]
        self.add_focus_module = config.add_focus_module
        self.torch_dtype = torch_dtype

        logger.info(f"num_image_token: {self.num_image_token}")
        logger.info(f"ps_version: {self.ps_version}")
        if vision_model is not None:
            self.vision_model = vision_model
            if self.vision_model.dtype != self.torch_dtype:
                self.vision_model.to(self.torch_dtype)
        else:
            self.vision_model = InternVisionModel(config.vision_config).to(self.torch_dtype)
        if language_model is not None:
            self.language_model = language_model
            if language_model.dtype != self.torch_dtype:
                self.language_model.to(self.torch_dtype)
        else:
            if "InternLM2ForCausalLM" in config.llm_config.architectures[0]:
                self.language_model = InternLM2ForCausalLMPi0(config.llm_config).to(self.torch_dtype)
            else:
                raise NotImplementedError(f"{config.llm_config.architectures[0]} is not implemented.")
        vit_hidden_size = config.vision_config.hidden_size
        llm_hidden_size = config.llm_config.hidden_size
        llm_head_dim = llm_hidden_size // config.llm_config.num_attention_heads

        # -----------------siglip---------------
        self.siglip = siglip
        if self.siglip is None and config.extra_vision_encoder_path is not None:
            self.siglip = SiglipModel.from_pretrained(
                config.extra_vision_encoder_path, config=config.extra_vision_config, torch_dtype=torch_dtype
            )
        elif self.siglip is not None:
            self.siglip = siglip.to(self.torch_dtype)
        else:
            logger.info("No extra Vison model(Siglip)")

        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size * int(1 / self.downsample_ratio) ** 2, dtype=self.torch_dtype),
            nn.Linear(vit_hidden_size * int(1 / self.downsample_ratio) ** 2, llm_hidden_size, dtype=self.torch_dtype),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size, dtype=self.torch_dtype),
        )
        action_config = config.action_config
        action_hidden_size = action_config.hidden_size
        self.fast_slow = fast_slow
        self.use_tactile = use_tactile
        if self.fast_slow is not None:
            self.fast_custom_embedding = nn.Parameter(torch.zeros(1, 1, action_hidden_size), requires_grad=True)
            self.fast_linear = nn.Linear(2048, 1024) # 2048 is the channel dim of clip, 1024 is the channel dim of siglip
        if self.use_tactile is not None:
            self.tactile_h = 320
            self.tactile_w = 240
            # self.tactile_vision_fusion = DualCrossAttention()
            # self.tactile_vision_fusion = CrossAttention()
            # self.gatting_head = nn.Sequential(nn.Linear(query_dim, 256), nn.ReLU(),nn.Linear(256, 1),nn.Sigmoid())
            self.tactile_gating = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(),nn.Linear(256, 2),nn.Sigmoid())
            # self.tactile_gating = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(),nn.Linear(256, 2))
            kwargs = {'img_size': [self.tactile_h, self.tactile_w], 'in_chans': 6, 'pos_embed_fn': 'sinusoidal'}
            tactile_encoder = VisionTransformer(
                patch_size=16,
                embed_dim=768,
                depth=12,
                num_heads=12,
                mlp_ratio=4,
                block_fn=partial(Block, attn_class=Attention),
                num_register_tokens=1,
                **kwargs,
            )
            # tactile_encoder =VisionTransformer(
            #         patch_size=16,
            #         embed_dim=384,
            #         depth=12,
            #         num_heads=6,
            #         mlp_ratio=4,
            #         block_fn=partial(Block, attn_class=Attention),
            #         num_register_tokens=1,
            #         **kwargs,
            #     )
            self.tactile_linear = nn.Linear(768, 1024)
            self.tactile_reduce_token = nn.Linear(int(self.tactile_h * self.tactile_w / (16 * 16)), 290)  # image branch uses 300
            self.tactile_custom_embedding = nn.Parameter(torch.zeros(1, 1, action_hidden_size), requires_grad=True)
            self.tactile_encoder = tactile_encoder
            self.forceresultant_encoder = nn.Sequential(
                nn.Linear(6, 256),
                nn.ReLU(),
                nn.Linear(256, 768)
            )
            self.marker_encoder = Marker_encoder()

        self.img_context_token_id = None
        self.conv_template = get_conv_template(self.template)
        if hasattr(config, "system_message"):
            self.system_message = config.system_message
        else:
            self.system_message = self.conv_template.system_message
        self.num_samples = 0

        if config.use_backbone_lora:
            self.wrap_backbone_lora(r=config.use_backbone_lora, lora_alpha=2 * config.use_backbone_lora)

        if config.use_llm_lora:
            self.wrap_llm_lora(r=config.use_llm_lora, lora_alpha=2 * config.use_llm_lora)

        # Action Expert related initialization
        if action_model is not None:
            self.action_model = action_model
            if self.action_model.dtype != self.torch_dtype:
                self.action_model.to(self.torch_dtype)
        else:
            # ORCA.INFO set compile flag
            self.action_model = ActionExpertModel(action_config, in_compile).to(self.torch_dtype)

        self.action_dim = action_config.action_dim
        action_head_dim = action_hidden_size // action_config.num_attention_heads

        # latent action expert related initialization
        latent_action_config = config.latent_action_config
        if config.training_phase is not None:
            self.enable_lam = True
            self.phase = config.training_phase
            self.latent_aciont_loss = False
            # GS.INFO add in_compile
            self.latent_action_model = LatentActionExpertModel(
                action_head_dim, config, latent_action_config, self.torch_dtype, in_compile=in_compile
            )
            latent_action_head_dim = self.latent_action_model.latent_action_head_dim
        else:
            self.enable_lam = False

        if self.siglip is not None:
            siglip_hidden_size = config.extra_vision_config.vision_config.hidden_size
            self.siglip_mlp1 = nn.Sequential(
                nn.LayerNorm(siglip_hidden_size * int(1 / self.siglip_down_sample_ratio) ** 2, dtype=self.torch_dtype),
                nn.Linear(
                    siglip_hidden_size * int(1 / self.siglip_down_sample_ratio) ** 2,
                    llm_hidden_size,
                    dtype=self.torch_dtype,
                ),
                nn.GELU(),
                nn.Linear(llm_hidden_size, action_hidden_size, dtype=self.torch_dtype),
            )
            self.custom_embedding = nn.Parameter(torch.zeros(1, 1, action_hidden_size), requires_grad=True)
            self.init_siglip_projector()
        self.k_proj_layers = nn.ModuleList(
            [
                nn.Linear(
                    llm_head_dim,  # 128 to 64
                    latent_action_head_dim if config.training_phase is not None else action_head_dim,
                    dtype=self.torch_dtype,
                )
                for _ in range(config.llm_config.num_hidden_layers)
            ]
        )
        self.v_proj_layers = nn.ModuleList(
            [
                nn.Linear(
                    llm_head_dim,
                    latent_action_head_dim if config.training_phase is not None else action_head_dim,
                    dtype=self.torch_dtype,
                )
                for _ in range(config.llm_config.num_hidden_layers)
            ]
        )
        self.time_embedder = TimestepEmbedder(action_hidden_size, dtype=self.torch_dtype)
        self.freq_embedder = TimestepEmbedder(action_hidden_size, dtype=self.torch_dtype)

        self.state_action_adaptor = nn.Sequential(
            nn.Linear(
                (action_config.action_dim * 2 if config.use_action_mask else action_config.action_dim),
                action_config.hidden_size,
                dtype=self.torch_dtype,
            ),
            nn.GELU(approximate="tanh"),
            nn.Linear(action_config.hidden_size, action_config.hidden_size, dtype=self.torch_dtype),
            nn.GELU(approximate="tanh"),
            nn.Linear(action_config.hidden_size, action_config.hidden_size, dtype=self.torch_dtype),
        )

        if config.depth_config:
            if (
                config.depth_config["head_depth"]["use_depth"]
                or config.depth_config["hand_left_depth"]["use_depth"]
                or config.depth_config["hand_right_depth"]["use_depth"]
                or config.depth_config["encoder"] == "2d_3d"
            ):
                self.action_vision_model = Dinov2Model(config.dinov2_config)
                if self.config.depth_config["encoder"] == "2d_rgb":
                    depth_num = 2
                else:
                    depth_num = 1

                self.action_vision_mlp1 = nn.Sequential(
                    nn.LayerNorm(768 * depth_num * int(1 / 0.25) ** 2, dtype=torch_dtype),
                    nn.Linear(768 * depth_num * int(1 / 0.25) ** 2, llm_hidden_size, dtype=torch_dtype),
                    nn.GELU(),
                    nn.Linear(llm_hidden_size, llm_hidden_size // 2, dtype=torch_dtype),
                )

                if config.depth_config["encoder"] == "2d_3d":
                    # self.cross_attn_module = CrossAttention(point_dim=1024, rgb_dim=1024, attn_dim=1024, num_heads=8)
                    self.cross_attn_module = DualCrossAttention(
                        point_dim=1024, rgb_dim=1024, attn_dim=1024, num_heads=8
                    )

            if (
                config.depth_config["head_depth"]["use_point_cloud"]
                or config.depth_config["hand_left_depth"]["use_point_cloud"]
                or config.depth_config["hand_right_depth"]["use_point_cloud"]
            ):
                if config.depth_config["encoder"] == "3d_rgb":
                    self.action_point_model = MultiStagePointNetEncoder(input_channels=6)
                else:
                    self.action_point_model = MultiStagePointNetEncoder(input_channels=3)

                self.action_point_mlp1 = nn.Sequential(
                    nn.LayerNorm(1024, dtype=self.torch_dtype),
                    nn.Linear(1024, llm_hidden_size, dtype=self.torch_dtype),
                    nn.GELU(),
                    nn.Linear(llm_hidden_size, llm_hidden_size // 2, dtype=self.torch_dtype),
                )

        self.final_layer = FinalLayer(action_hidden_size, self.action_dim).to(self.torch_dtype)
        self.init_linear_weights()
        if self.add_focus_module:
            self.focus_embeddings = nn.Embedding(self.action_model.state_token_num - 3, action_config.hidden_size)
            self.init_focus_weights()

        # Noise scheduluar related initialization
        self.pred_horizon = config.action_config.action_horizon
        noise_scheduler_config = config.noise_schedular_config
        self.num_train_timestamps = noise_scheduler_config["num_train_timesteps"]
        self.num_inference_timesteps = 1
        
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=noise_scheduler_config["num_train_timesteps"],
            beta_schedule=noise_scheduler_config["beta_schedule"],
            prediction_type=noise_scheduler_config["prediction_type"],
            clip_sample=noise_scheduler_config["clip_sample"],
        )
        self.noise_scheduler_sample = DPMSolverMultistepScheduler(
            num_train_timesteps=noise_scheduler_config["num_train_timesteps"],
            beta_schedule=noise_scheduler_config["beta_schedule"],
            prediction_type=noise_scheduler_config["prediction_type"],
        )

    def init_focus_weights(self) -> None:
        if self.add_focus_module:
            nn.init.xavier_uniform_(self.focus_embeddings.weight)

    def init_siglip_projector(self) -> None:
        # Initialize the siglip related
        nn.init.normal_(self.siglip_mlp1[1].weight, std=0.02)
        nn.init.normal_(self.siglip_mlp1[3].weight, std=0.02)
        nn.init.constant_(self.siglip_mlp1[1].bias, 0)
        nn.init.constant_(self.siglip_mlp1[3].bias, 0)

    def init_linear_weights(self) -> None:
        # Initialize the kv cache projector
        for k_linear, v_linear in zip(self.k_proj_layers, self.v_proj_layers):
            nn.init.xavier_uniform_(k_linear.weight)
            nn.init.xavier_uniform_(v_linear.weight)
            if k_linear.bias is not None:
                nn.init.constant_(k_linear.bias, 0)
            if v_linear.bias is not None:
                nn.init.constant_(v_linear.bias, 0)

        # Initialize timestep and control freq embedding MLP
        nn.init.normal_(self.time_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.freq_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.freq_embedder.mlp[2].weight, std=0.02)
        # Initialize the final layer: zero-out the final linear layer
        nn.init.constant_(self.final_layer.ffn_final.fc2.weight, 0)
        nn.init.constant_(self.final_layer.ffn_final.fc2.bias, 0)

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        if int(h * scale_factor) / scale_factor != h or int(w * scale_factor) / scale_factor != w:
            w_ = int(int(w * scale_factor) / scale_factor)
            h_ = int(int(h * scale_factor) / scale_factor)
            x = F.interpolate(x.permute(0, 3, 1, 2), size=(w_, h_), mode="bilinear", align_corners=False)
            x = x.permute(0, 2, 3, 1).contiguous()
            n, w, h, c = x.size()
        # N, W, H, C --> N, W, H * scale, C // scale
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
        x = x.permute(0, 2, 1, 3).contiguous()
        # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
        x = x.view(n, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor * scale_factor)))
        if self.ps_version == "v1":
            warnings.warn(
                "In ps_version 'v1', the height and width have not been swapped back, "
                "which results in a transposed image."
            )
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=False, return_dict=True
            ).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=True, return_dict=True
            ).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)
        return vit_embeds

    # 2d rgb + 2d depth
    def extract_action_vision_feature(self, pixel_values, depth_values):
        if self.select_layer == -1:
            if self.config.depth_config["encoder"] == "2d_rgb":
                rgb_vit_embeds = self.action_vision_model(
                    pixel_values=pixel_values, output_hidden_states=False, return_dict=True
                ).last_hidden_state

            depth_vit_embeds = self.action_vision_model(
                pixel_values=depth_values, output_hidden_states=False, return_dict=True
            ).last_hidden_state
        else:
            if self.config.depth_config["encoder"] == "2d_rgb":
                rgb_vit_embeds = self.action_vision_model(
                    pixel_values=pixel_values, output_hidden_states=True, return_dict=True
                ).hidden_states[self.select_layer]

            depth_vit_embeds = self.action_vision_model(
                pixel_values=depth_values, output_hidden_states=True, return_dict=True
            ).hidden_states[self.select_layer]

        depth_vit_embeds = depth_vit_embeds[:, 1:, :]  # 16,1024,768
        h = w = int(depth_vit_embeds.shape[1] ** 0.5)
        depth_vit_embeds = depth_vit_embeds.reshape(depth_vit_embeds.shape[0], h, w, -1)
        depth_vit_embeds = self.pixel_shuffle(depth_vit_embeds, scale_factor=0.25)
        depth_vit_embeds = depth_vit_embeds.reshape(depth_vit_embeds.shape[0], -1, depth_vit_embeds.shape[-1])

        if self.config.depth_config["encoder"] == "2d_rgb":
            rgb_vit_embeds = rgb_vit_embeds[:, 1:, :]  # 16,1024,768
            h = w = int(rgb_vit_embeds.shape[1] ** 0.5)
            rgb_vit_embeds = rgb_vit_embeds.reshape(rgb_vit_embeds.shape[0], h, w, -1)  # 16,32,32,768
            rgb_vit_embeds = self.pixel_shuffle(rgb_vit_embeds, scale_factor=0.25)  # 16,8,8,12288
            rgb_vit_embeds = rgb_vit_embeds.reshape(
                rgb_vit_embeds.shape[0], -1, rgb_vit_embeds.shape[-1]
            )  # 16,64,12288
            vit_embeds = torch.cat([rgb_vit_embeds, depth_vit_embeds], dim=-1)  # 16,64,24576
            vit_embeds = self.action_vision_mlp1(vit_embeds)  # 16,64,1024
        else:
            vit_embeds = self.action_vision_mlp1(depth_vit_embeds)  # 16,64,1024

        return vit_embeds

    # 3d rgb + 3d point
    def extract_point_cloud_feature(self, depth_point_values, color_point_values):
        if self.config.depth_config["encoder"] == "3d_rgb":
            point_embeds = torch.cat([depth_point_values, color_point_values], dim=1)
        else:
            point_embeds = depth_point_values

        point_embeds = self.action_point_model(point_embeds)
        point_embeds = self.action_point_mlp1(point_embeds).unsqueeze(1)
        return point_embeds

    # 2d rgb + 3d point
    def extract_depth_mixed_feature(self, pixel_values, depth_point_values):
        point_embeds = self.action_point_model(depth_point_values)  # [16, 1024]
        point_embeds = self.action_point_mlp1(point_embeds).unsqueeze(1)  # [16, 1, 1024]

        if self.select_layer == -1:
            rgb_vit_embeds = self.action_vision_model(
                pixel_values=pixel_values, output_hidden_states=False, return_dict=True
            ).last_hidden_state
        else:
            rgb_vit_embeds = self.action_vision_model(
                pixel_values=pixel_values, output_hidden_states=True, return_dict=True
            ).hidden_states[self.select_layer]

        rgb_vit_embeds = rgb_vit_embeds[:, 1:, :]  # 16,1024,768

        h = w = int(rgb_vit_embeds.shape[1] ** 0.5)
        rgb_vit_embeds = rgb_vit_embeds.reshape(rgb_vit_embeds.shape[0], h, w, -1)  # 16,32,32,768
        rgb_vit_embeds = self.pixel_shuffle(rgb_vit_embeds, scale_factor=0.25)  # 16,8,8,12288
        rgb_vit_embeds = rgb_vit_embeds.reshape(rgb_vit_embeds.shape[0], -1, rgb_vit_embeds.shape[-1])  # 16,64,12288
        rgb_vit_embeds = self.action_vision_mlp1(rgb_vit_embeds)  # 16,64,1024

        mix_embeds = self.cross_attn_module(rgb_vit_embeds, point_embeds)
        return mix_embeds

    def calc_vlm_loss(
        self,
        vlm_logits: Optional[torch.Tensor],
        ignore_flag: bool,
        labels: Optional[torch.LongTensor] = None,
        loss_weight: Optional[List] = None,
        loss_reduction_all_gather: Optional[bool] = False,
    ) -> Optional[float]:
        loss = None
        if labels is not None and loss_weight is not None:
            loss_weight = torch.tensor(loss_weight, dtype=torch.float32, device=labels.device)
            # Shift so that tokens < n predict n
            shift_logits = vlm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            shift_weights = loss_weight[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss(reduction="none")
            shift_logits = shift_logits.view(-1, self.language_model.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_weights = shift_weights.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            shift_weights = shift_weights.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

            shift_weights_sum = shift_weights.sum()
            if loss_reduction_all_gather:
                dist.all_reduce(shift_weights_sum, op=dist.ReduceOp.AVG)

            loss = loss * shift_weights
            loss = loss.sum() / shift_weights_sum
            if ignore_flag:
                loss = loss * 0.0
        elif labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = vlm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.language_model.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)
            if ignore_flag:
                loss = loss * 0.0
        return loss

    def calc_action_diffusion_loss(
        self,
        action_logits: torch.FloatTensor,
        action_gts: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
        noise: Optional[torch.FloatTensor] = None,
        pred_type: str = "sample",
    ) -> torch.Tensor:
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = action_gts
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")
        if action_mask is not None:
            loss_original = F.mse_loss(action_logits, target, reduction="none")
            loss_masked = loss_original * action_mask
            loss = loss_masked.sum() / action_mask.sum()
        else:
            loss = F.mse_loss(action_logits, target)
        return loss

    def condition_sample(
        self,
        state: torch.Tensor,
        action_mask: torch.Tensor,
        vlm_key_values_downsample: torch.FloatTensor,
        attention_mask: torch.Tensor,
        action_depth_embeds: torch.Tensor,
        ctrl_freqs: int = 30,
        vit_embeds: torch.Tensor = None,
        fast_vit_embeds:  torch.Tensor = None,
        tactile_vit_embeds:  torch.Tensor = None,

    ):
        
        state_traj = self.state_action_adaptor(state)  # (B, 1, C)
        device, dtype = state_traj.device, state_traj.dtype
        # Sample noise that we'll add to the actions
        noisy_action = torch.randn(
            size=(state_traj.shape[0], self.pred_horizon, self.action_dim), device=device, dtype=dtype
        )
        fast_noisy_action = noisy_action
        # Set step values
        self.noise_scheduler_sample.set_timesteps(self.num_inference_timesteps)

        # ORCA.INFO: do not use runtime data and dynamic const
        if self.action_model.in_compile:
            
            attention_mask = attention_mask.expand(self.action_model.tgt_len, -1)
            attention_mask = torch.cat(
                [attention_mask.to(self.action_model.basic_mask.dtype) * 0, self.action_model.basic_mask], dim=-1
            )

        # action_mask = action_mask.expand(-1, self.pred_horizon, -1)
        if action_mask is not None:
            action_mask = action_mask.expand(-1, self.pred_horizon, -1)
        fast_vit_embeds = self.fast_linear(fast_vit_embeds)
        for idx,t in enumerate(self.noise_scheduler_sample.timesteps):

            if action_mask is not None:
                action_traj = torch.cat([noisy_action, action_mask], dim=2)
                fast_action_traj = torch.cat([fast_noisy_action, action_mask], dim=2)
            else:
                action_traj = torch.cat([noisy_action], dim=2)
                fast_action_traj = torch.cat([fast_noisy_action], dim=2)
            action_traj = self.state_action_adaptor(action_traj)  # (B, H, C)
            fast_action_traj = self.state_action_adaptor(fast_action_traj)  # (B, H, C)
            timestep_tokens = self.time_embedder(
                t * torch.ones_like(ctrl_freqs, dtype=ctrl_freqs.dtype).to(device)
            )  # (B, 1, C)
            freq_tokens = self.freq_embedder(ctrl_freqs)  # (B, 1, C)
            state_action_trajs_w_tfps = torch.cat([timestep_tokens, freq_tokens, state_traj, action_traj], dim=1)
            fast_state_action_trajs_w_tfps = torch.cat([timestep_tokens, freq_tokens, state_traj, fast_action_traj], dim=1)
            
            if self.add_focus_module:
                focus_embeddings = self.focus_embeddings.weight.reshape(1, -1, timestep_tokens.shape[2])
                focus_embeddings = focus_embeddings.expand(timestep_tokens.shape[0], -1, -1)
                state_action_trajs_w_tfps = torch.cat([focus_embeddings, state_action_trajs_w_tfps], dim=1)
            if self.siglip is not None:
                state_action_trajs_w_tfps = torch.cat(
                    [vit_embeds, self.custom_embedding.repeat(vit_embeds.shape[0], 1, 1), state_action_trajs_w_tfps],
                    dim=1,
                )

            # Predict the model output
            # ORCA.INFO: bug of torch.compile, arguments ordered by consumer
            # model_output = self.action_model(state_action_trajs_w_tfps, vlm_key_values_downsample, attention_mask)
            use_cache = False if self.action_model.in_compile else None
            
            
            if tactile_vit_embeds is not None:
                
               
                gating_score = self.tactile_gating(tactile_vit_embeds).mean(dim=1)
                print('[whether use tactile]', gating_score.mean() > 0.6) # if gating score is greater than 0.6, use tactile
                
                fast_tactile_vit_embeds = torch.cat([tactile_vit_embeds],dim=1).squeeze(0)
                
                state_action_trajs_w_tfps = torch.cat(
             [fast_tactile_vit_embeds, self.tactile_custom_embedding.repeat(fast_tactile_vit_embeds.shape[0], 1, 1), state_action_trajs_w_tfps],
              dim=1,)
            else:
                state_action_trajs_w_tfps = torch.cat(
             [fast_vit_embeds, self.fast_custom_embedding.repeat(fast_vit_embeds.shape[0], 1, 1), state_action_trajs_w_tfps],
              dim=1,)
            
            model_output = self.action_model(
                state_action_trajs_w_tfps, attention_mask, vlm_key_values_downsample, use_cache=use_cache, use_tactile=gating_score
            )
           
            
            state_action_output_tokens = model_output[0]
            action_output_tokens = state_action_output_tokens[:, -self.pred_horizon :, ...]
            action_output = self.final_layer(action_output_tokens)

            # Compute previous actions: x_t -> x_t-1
            noisy_action = self.noise_scheduler_sample.step(action_output, t, noisy_action).prev_sample
            noisy_action = noisy_action.to(dtype)
            fast_noisy_action = noisy_action
            fast_noisy_action = noisy_action.to(dtype)
        
        return noisy_action,gating_score

    def siglip_process(self, siglip_pixel_values=None):
        assert siglip_pixel_values is not None
        bs, image_num, channel, h, w = siglip_pixel_values.shape
        vit_embeds = self.siglip.get_image_features(
            pixel_values=siglip_pixel_values.reshape(bs * image_num, channel, h, w)
        )["last_hidden_state"]
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.siglip_down_sample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = vit_embeds.reshape(bs, image_num * vit_embeds.shape[-2], vit_embeds.shape[-1])
        vit_embeds = self.siglip_mlp1(vit_embeds)
        return vit_embeds

    def split_tensor_by_half_image(self, tensor: torch.Tensor, b: int):
        """Split batch dimension: first half slow images, second half fast head images."""
        # print("split_tensor_by_half_image called")
        n = tensor.shape[0] // b  # 

        tensor = tensor.view(b, n, *tensor.shape[1:])  # (b, n, ...)
        split_idx = 3

        first_half = tensor[:, :3]     # (b, n//2, ...)
        second_half = tensor[:, 3:6]    # (b, n - n//2, ...)

        first_half_flat = first_half.reshape(-1, *tensor.shape[2:])  # ((n//2)*b, ...)
        second_half_flat = second_half.reshape(-1, *tensor.shape[2:])
        
        return first_half_flat, second_half_flat
    def common_process_fast(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_flags: Optional[torch.LongTensor] = None,
        return_dict: Optional[bool] = True,
        batch_size: int = None,
        cached_vlm_features: List = None,
    ) -> Tuple[torch.FloatTensor, int, int]:
        """Fast path: split slow vs fast images per batch (fast is the trailing views in each batch)."""
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        # print(f"\n**fast pixel_value_shape: {pixel_values.shape}")
        # print(f"**fast image_flags_shape: {image_flags.shape}")
        pixel_values, fast_pixel_values = self.split_tensor_by_half_image(pixel_values, batch_size)
        image_flags, fast_image_flags = self.split_tensor_by_half_image(image_flags, batch_size)
        # for i in range(pixel_values.shape[0]):
        #     img_tensor = pixel_values[i]


        #     # float32 + CPU + HWC + uint8 for debug dump
        #     img_np = (img_tensor.float().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        #     img = Image.fromarray(img_np)
        #     img.save(f"slow_image_{i}.png")
        # for i in range(fast_pixel_values.shape[0]):
        #     img_tensor = fast_pixel_values[i]


        #     # float32 + CPU + HWC + uint8 for debug dump
        #     img_np = (img_tensor.float().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

        #     img = Image.fromarray(img_np)
        #     img.save(f"fast_image_{i}.png")
        # print(f"\n**fast pixel_value_shape: {pixel_values.shape}")
        # print(f"**fast image_flags_shape: {image_flags.shape}")
        image_flags = image_flags.squeeze(-1)
        input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()
        fast_input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()
        input_ids = input_ids.reshape(-1)
        selected = input_ids == self.img_context_token_id
        # Slow (main) image branch
        
        if cached_vlm_features is None:
           
            vit_embeds = self.extract_feature(pixel_values)
        
            # ORCA.INFO do not use runtime data
            if not self.in_compile:
                vit_embeds = vit_embeds[image_flags == 1] #single image: bx256x2024; two image: (2b)x256x2048
            
            vit_batch_size = pixel_values.shape[0]

            B, N, C = input_embeds.shape
            # ORCA.INFO use -1 for dynamic dim
            # input_embeds = input_embeds.reshape(B * N, C)
            input_embeds = input_embeds.reshape(-1, C)

            if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
                print(
                    f"dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}"
                )

            # ORCA.INFO use -1 for dynamic dim
            # input_ids = input_ids.reshape(B * N)
            
            
            # ORCA.INFO do not use runtime data
            #torch.Size([1536, 2048]) torch.Size([1536, 2048])
            # print('++++++',input_embeds[selected].shape,vit_embeds.shape)
            if self.in_compile:
                input_embeds[selected] = vit_embeds.reshape(-1, C)
            else:
                try:
                    input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C)
                except Exception as e:
                    vit_embeds = vit_embeds.reshape(-1, C)
                    print(
                        f"warning: {e}, input_embeds[selected].shape={input_embeds[selected].shape}, "
                        f"vit_embeds.shape={vit_embeds.shape}"
                    )
                    n_token = selected.sum()
                    input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds[:n_token]
            
            # ORCA.INFO use -1 for dynamic dim
            # input_embeds = input_embeds.reshape(B, N, C)
            input_embeds = input_embeds.reshape(B, -1, C) #2x837x2048
            
            # Wrap the InternVL into a isolated model, easy to change the model implemetation
            vlm_outputs = self.language_model(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                return_dict=return_dict,
            )
            vlm_key_values = vlm_outputs.past_key_values  # kv_cache(multi_head) of each decoder layer

            # Project vlm kv_cache head dim into action expert head dim
            vlm_key_values_downsample = []
            for vlm_key_value, k_proj, v_proj in zip(vlm_key_values, self.k_proj_layers, self.v_proj_layers):
                vlm_key_values_downsample.append((k_proj(vlm_key_value[0]), v_proj(vlm_key_value[1])))
        else:
            vlm_key_values_downsample = cached_vlm_features
        # print('----',vlm_key_values_downsample[0].shape)
        
        
        # Fast image branch
        # import time
        # start_time = time.time()
        fast_image_flags = fast_image_flags.squeeze(-1)
        # fast_input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

        fast_vit_embeds = self.extract_feature(fast_pixel_values)
        
        
        if not self.in_compile:
            fast_vit_embeds = fast_vit_embeds[fast_image_flags == 1] #single image: bx256x2024; two image: (2b)x256x2048
        vit_batch_size = pixel_values.shape[0]
        B, N, C = fast_input_embeds.shape
        # ORCA.INFO do not use runtime data
        
        input_ids = input_ids.reshape(-1)

        
        fast_input_embeds = fast_input_embeds.reshape(-1, C)
        
        # ORCA.INFO use -1 for dynamic dim
        input_embeds = input_embeds.reshape(B * N, C)
        
        # ORCA.INFO use -1 for dynamic dim
        input_ids = input_ids.reshape(B * N)
        if self.in_compile:
            fast_input_embeds[selected] = fast_vit_embeds.reshape(-1, C)
        else:
            try:
                fast_input_embeds[selected] = fast_input_embeds[selected] * 0.0 + fast_vit_embeds.reshape(-1, C)
            except Exception as e:
                fast_vit_embeds = fast_vit_embeds.reshape(-1, C)
                print(
                    f"warning: {e}, input_embeds[selected].shape={fast_input_embeds[selected].shape}, "
                    f"vit_embeds.shape={fast_vit_embeds.shape}"
                )
                n_token = selected.sum()
                fast_input_embeds[selected] = fast_input_embeds[selected] * 0.0 + fast_vit_embeds[:n_token]
        fast_input_embeds = fast_input_embeds.reshape(B, -1, C)
        # # ORCA.INFO use -1 for dynamic dim
        # # input_embeds = input_embeds.reshape(B, N, C)
        # # input_embeds = input_embeds.reshape(B, -1, C) #2x837x2048

        # end_time = time.time()
        # elapsed_time_s = end_time- start_time
        
        # model_logger.info(f"=====Inference fffvvv time: {elapsed_time_s:.6f} s")
        # fast_input_embeds = torch.Tensor([0.0])
        
        return vlm_key_values_downsample, B, fast_input_embeds

    def common_process(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_flags: Optional[torch.LongTensor] = None,
        return_dict: Optional[bool] = True,
    ) -> Tuple[torch.FloatTensor, int, int]:
        # Align with original InternVL implementation style
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        image_flags = image_flags.squeeze(-1)
        input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

        vit_embeds = self.extract_feature(pixel_values)
        # ORCA.INFO do not use runtime data
        if not self.in_compile:
            vit_embeds = vit_embeds[image_flags == 1]
        vit_batch_size = pixel_values.shape[0]

        B, N, C = input_embeds.shape
        # ORCA.INFO use -1 for dynamic dim
        # input_embeds = input_embeds.reshape(B * N, C)
        input_embeds = input_embeds.reshape(-1, C)

        if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
            print(
                f"dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}"
            )
        
        # ORCA.INFO use -1 for dynamic dim
        # input_ids = input_ids.reshape(B * N)
        input_ids = input_ids.reshape(-1)

        selected = input_ids == self.img_context_token_id
        # ORCA.INFO do not use runtime data
        if self.in_compile:
            input_embeds[selected] = vit_embeds.reshape(-1, C)
        else:
            try:
                input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C)
            except Exception as e:
                vit_embeds = vit_embeds.reshape(-1, C)
                print(
                    f"warning: {e}, input_embeds[selected].shape={input_embeds[selected].shape}, "
                    f"vit_embeds.shape={vit_embeds.shape}"
                )
                n_token = selected.sum()
                input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds[:n_token] #input_embeds torch.Size([6282, 2048]) vit_embeds torch.Size([1536, 2048])

        # ORCA.INFO use -1 for dynamic dim
        # input_embeds = input_embeds.reshape(B, N, C)
        input_embeds = input_embeds.reshape(B, -1, C)

        # Wrap the InternVL into a isolated model, easy to change the model implemetation
        vlm_outputs = self.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            return_dict=return_dict,
        )
        vlm_key_values = vlm_outputs.past_key_values  # kv_cache(multi_head) of each decoder layer

        # Project vlm kv_cache head dim into action expert head dim
        vlm_key_values_downsample = []
        for vlm_key_value, k_proj, v_proj in zip(vlm_key_values, self.k_proj_layers, self.v_proj_layers):
            vlm_key_values_downsample.append((k_proj(vlm_key_value[0]), v_proj(vlm_key_value[1])))
        return vlm_key_values_downsample, B

    def siglip_transform(self, pixel_values, target_size=(384, 384)):
        imagenet_mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).to(pixel_values.device)  # [1, C, 1, 1] for broadcasting
        imagenet_std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).to(pixel_values.device)  # [1, C, 1, 1] for broadcasting

        # Denormalize from ImageNet stats
        x_original = pixel_values * imagenet_std + imagenet_mean
        x_original = F.interpolate(x_original, size=target_size, mode="bilinear", align_corners=False)
        x_original = x_original.reshape(-1, 3, x_original.shape[1], target_size[-2], target_size[-1])

        new_mean = torch.tensor(SIGLIP_MEAN).view(1, 1, 3, 1, 1).to(x_original.device)
        new_std = torch.tensor(SIGLIP_STD).view(1, 1, 3, 1, 1).to(x_original.device)

        # Renormalize to SigLIP input stats
        x_siglip = (x_original - new_mean) / new_std
        x_siglip = x_siglip
        return x_siglip.to(pixel_values.dtype)

    def save_training_gt_data(self, **kwargs):
        if not self.save_gt_data or self.current_batch_idx >= self.max_batches_per_epoch:
            return
        if self.gt_save_dir is None:
            runname = os.environ["RUNNAME"]
            self.gt_save_dir = os.path.join(
                "./experiment", runname, f'gt/{datetime.now().strftime("%Y%m%d_%H%M")}'
            )
        os.makedirs(self.gt_save_dir, exist_ok=True)

        save_data = {}

        try:
            for key, value in kwargs.items():
                if value is not None:
                    if torch.is_tensor(value):
                        save_data[key] = safe_tensor_to_numpy(value)
                        if key == "action_gts":
                            save_data[f"{key}_shape"] = list(value.shape)
                    elif isinstance(value, (int, float, str, bool, list, dict)):
                        save_data[key] = value
                    elif hasattr(value, "__iter__") and not isinstance(value, str):
                        try:
                            save_data[key] = np.array(value)
                        except Exception:
                            print(f"Warning: cannot save parameter {key}: unsupported type {type(value)}")
                            continue
                    else:
                        print(f"Warning: skipping parameter {key}: unsupported type {type(value)}")
                        continue

            save_data["metadata"] = {
                "epoch": self.current_epoch,
                "batch_idx": self.current_batch_idx,
                "global_step": self.global_step,
                "timestamp": datetime.now().isoformat(),
                "batch_size": self._get_batch_size_from_kwargs(kwargs),
                "has_fast_action": "fast_action_gts" in kwargs and kwargs["fast_action_gts"] is not None,
                "has_action_mask": "action_mask" in kwargs and kwargs["action_mask"] is not None,
                "has_fast_slow": getattr(self, "fast_slow", None) is not None,
                "original_dtype": self._get_original_dtype_from_kwargs(kwargs),
                "saved_params": list(save_data.keys()),
            }

            def generate_safe_filename():
                """Build a unique base filename to avoid overwriting existing dumps."""
                epoch = self.current_epoch
                batch_idx = self.current_batch_idx
                global_step = self.global_step

                if isinstance(epoch, float) and epoch != int(epoch):
                    # e.g. epoch 1.25 -> "1_2500"
                    epoch_str = f"{int(epoch)}_{int((epoch - int(epoch)) * 10000):04d}"
                else:
                    epoch_str = f"{int(epoch):04d}"

                base_filename = f"gt_data_ep_{epoch_str}_batch_{batch_idx:04d}_step_{global_step:06d}"

                version = 0
                filename = base_filename

                while True:
                    full_path = os.path.join(self.gt_save_dir, f"{filename}.npz")
                    if not os.path.exists(full_path):
                        break
                    version += 1
                    filename = f"{base_filename}_v{version:02d}"

                return filename

            filename = generate_safe_filename()
            filepath = os.path.join(self.gt_save_dir, f"{filename}.npz")

            np.savez_compressed(filepath, **save_data)

            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                epoch_display = (
                    f"{self.current_epoch:.4f}" if isinstance(self.current_epoch, float) else str(self.current_epoch)
                )
                saved_params = [k for k in save_data.keys() if k != "metadata"]
                print(f"GT data saved: {filename}.npz (epoch: {epoch_display}, batch: {self.current_batch_idx})")
                print(f"  Saved parameters: {', '.join(saved_params)}")

        except Exception as e:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(f"Warning: failed to save GT data: {e}")

    def _get_batch_size_from_kwargs(self, kwargs):
        """Infer batch size from common tensor kwargs."""
        for key in ["action_gts", "fast_action_gts", "state", "fast_state"]:
            if key in kwargs and kwargs[key] is not None:
                tensor = kwargs[key]
                if torch.is_tensor(tensor) and len(tensor.shape) > 0:
                    return tensor.shape[0]

        return 0

    def _get_original_dtype_from_kwargs(self, kwargs):
        """Infer a representative dtype string from kwargs."""
        if "action_gts" in kwargs and kwargs["action_gts"] is not None:
            tensor = kwargs["action_gts"]
            if torch.is_tensor(tensor):
                return str(tensor.dtype)

        for key in ["fast_action_gts", "state", "fast_state"]:
            if key in kwargs and kwargs[key] is not None:
                tensor = kwargs[key]
                if torch.is_tensor(tensor):
                    return str(tensor.dtype)

        return "unknown"

    # Core logic for Pi-0 model forward
    def forward(
        self,
        pixel_values: torch.FloatTensor,
        depth_dict: Optional[dict] = None,
        videos: torch.FloatTensor = None,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_flags: Optional[torch.LongTensor] = None,
        state: torch.Tensor = None,
        ctrl_freqs: int = None,
        action_gts: torch.Tensor = None,
        action_mask: torch.Tensor = None,
        latent_action_state: torch.Tensor = None,
        latent_action_tokens: torch.Tensor = None,
        state_mask: torch.Tensor = None,
        return_dict: Optional[bool] = None,
        fast_action_gts: torch.Tensor = None,
        fast_action_mask: torch.Tensor = None,
        fast_state: torch.Tensor = None,
        fast_state_mask: torch.Tensor = None,
        fast_ctrl_freqs: int = None,
        tactile_action_gts: torch.Tensor = None,
        tactile_action_mask: torch.Tensor = None,
        tactile_state: torch.Tensor = None,
        tactile_state_mask: torch.Tensor = None,
        tactile_ctrl_freqs: int = None,
        cached_vlm_features: List = None,
        tactile_value: torch.Tensor = None,
        **kwargs,
    ) -> Union[Tuple, ActionModelOutputWithPast]:
        # logging.info_once(
        #     f"self.focus_embeddings.weight.max&min:{self.focus_embeddings.weight.max()},{self.focus_embeddings.weight.min()}"
        # )

        start_time = time.time()
        if self.fast_slow is None:
            vlm_key_values_downsample, B = self.common_process(
            pixel_values,
            input_ids,
            attention_mask,
            position_ids,
            image_flags,
            return_dict,
        )
        else:
            batch_size = fast_state.shape[0]
            
            vlm_key_values_downsample, B, fast_vit_embeds = self.common_process_fast(
                pixel_values, 
                input_ids,
                attention_mask,
                position_ids,
                image_flags,
                return_dict,
                batch_size,
                cached_vlm_features
            )
        vlm_key_values_downsample_temp = vlm_key_values_downsample
        end_time = time.time()
        elapsed_time_s = end_time- start_time
        
        
        start_time = time.time()
        # if self.use_tactile is not None:
        #     n = pixel_values.shape[0] // batch_size
        #     tactile_tensor = pixel_values.view(batch_size, n, *pixel_values.shape[1:])[:,6:8]
        #     tactile_tensor = F.interpolate(tactile_tensor.reshape(batch_size,6,448,448), size=(320, 240), mode='bilinear', align_corners=False)

            
        #     with autocast(dtype=self.torch_dtype):
        #         tactile_vit_embeds = self.tactile_encoder(tactile_tensor).to(self.torch_dtype)
            
        #     tactile_vit_embeds = self.tactile_linear(tactile_vit_embeds)
        #     tactile_vit_embeds = tactile_vit_embeds.transpose(1, 2)         # [B, D, T_in] = [1, 768, 866]
        #     tactile_vit_embeds = self.tactile_reduce_token(tactile_vit_embeds)            # [B, D, T_out] = [1, 768, 248]
        #     tactile_vit_embeds = tactile_vit_embeds.transpose(1, 2)
        if self.use_tactile == 'image':
            n = pixel_values.shape[0] // batch_size
            tactile_tensor = pixel_values.view(batch_size, n, *pixel_values.shape[1:])[:,6:8]
            tactile_tensor = F.interpolate(tactile_tensor.reshape(batch_size,6,448,448), size=(320, 240), mode='bilinear', align_corners=False)

            
            with autocast(dtype=self.torch_dtype):
                tactile_vit_embeds = self.tactile_encoder(tactile_tensor).to(self.torch_dtype)
            
            tactile_vit_embeds = self.tactile_linear(tactile_vit_embeds)
            tactile_vit_embeds = tactile_vit_embeds.transpose(1, 2)         # [B, D, T_in] = [1, 68, 866]
            tactile_vit_embeds = self.tactile_reduce_token(tactile_vit_embeds)            # [B, D, T_out] = [1, 768, 248]
            tactile_vit_embeds = tactile_vit_embeds.transpose(1, 2)
        if self.use_tactile == 'forceresultant':
            tactile_vit_embeds = self.forceresultant_encoder(tactile_value.unsqueeze(0))
            tactile_vit_embeds = self.tactile_linear(tactile_vit_embeds)
            
        if self.use_tactile == 'marker2d':
            tactile_vit_embeds = self.marker_encoder(tactile_value)
            tactile_vit_embeds = self.tactile_linear(tactile_vit_embeds)
        end_time = time.time()
        elapsed_time_s = end_time- start_time

        if (depth_dict is not None) and (len(depth_dict) != 0):
            action_depth_embeds = []
            B = pixel_values.shape[0] // 3
            if self.config.depth_config["encoder"] == "2d" or self.config.depth_config["encoder"] == "2d_rgb":
                if self.config.depth_config["head_depth"]["use_depth"]:
                    action_depth_embeds_head = self.extract_action_vision_feature(
                        pixel_values[:B, :, :, :], depth_dict["head_depth_values"]
                    )
                    action_depth_embeds.append(action_depth_embeds_head)
                if self.config.depth_config["hand_left_depth"]["use_depth"]:
                    action_depth_embeds_left = self.extract_action_vision_feature(
                        pixel_values[B : 2 * B, :, :, :], depth_dict["hand_left_depth_values"]
                    )
                    action_depth_embeds.append(action_depth_embeds_left)
                if self.config.depth_config["hand_right_depth"]["use_depth"]:
                    action_depth_embeds_right = self.extract_action_vision_feature(
                        pixel_values[2 * B :, :, :, :], depth_dict["hand_right_depth_values"]
                    )
                    action_depth_embeds.append(action_depth_embeds_right)

            if self.config.depth_config["encoder"] == "3d" or self.config.depth_config["encoder"] == "3d_rgb":
                if self.config.depth_config["head_depth"]["use_point_cloud"]:
                    action_depth_embeds_head = self.extract_point_cloud_feature(
                        depth_dict["head_depth_point_cloud"], depth_dict["head_color_point_cloud"]
                    )
                    action_depth_embeds.append(action_depth_embeds_head)
                if self.config.depth_config["hand_left_depth"]["use_point_cloud"]:
                    action_depth_embeds_left = self.extract_point_cloud_feature(
                        depth_dict["hand_left_depth_point_cloud"], depth_dict["hand_left_color_point_cloud"]
                    )
                    action_depth_embeds.append(action_depth_embeds_left)
                if self.config.depth_config["hand_right_depth"]["use_point_cloud"]:
                    action_depth_embeds_right = self.extract_point_cloud_feature(
                        depth_dict["hand_right_depth_point_cloud"], depth_dict["hand_right_color_point_cloud"]
                    )
                    action_depth_embeds.append(action_depth_embeds_right)

            if self.config.depth_config["encoder"] == "2d_3d":
                if self.config.depth_config["head_depth"]["use_point_cloud"]:
                    action_depth_embeds_head = self.extract_depth_mixed_feature(
                        pixel_values[:B, :, :, :], depth_dict["head_depth_point_cloud"]
                    )
                    action_depth_embeds.append(action_depth_embeds_head)
                if self.config.depth_config["hand_left_depth"]["use_point_cloud"]:
                    action_depth_embeds_left = self.extract_depth_mixed_feature(
                        pixel_values[B : 2 * B, :, :, :], depth_dict["hand_left_depth_point_cloud"]
                    )
                    action_depth_embeds.append(action_depth_embeds_left)
                if self.config.depth_config["hand_right_depth"]["use_point_cloud"]:
                    action_depth_embeds_right = self.extract_depth_mixed_feature(
                        pixel_values[2 * B :, :, :, :], depth_dict["hand_right_depth_point_cloud"]
                    )
                    action_depth_embeds.append(action_depth_embeds_right)

            action_depth_embeds = torch.cat(action_depth_embeds, dim=1)
        else:
            action_depth_embeds = torch.empty(0, device=pixel_values.device, dtype=pixel_values.dtype)

        if self.siglip is not None:
            siglip_pixel_values = self.siglip_transform(pixel_values=pixel_values)
            vit_embeds = self.siglip_process(siglip_pixel_values)
        else:
            vit_embeds = None

        if self.enable_lam == True:
            if videos != None:
                (
                    latent_action_loss,
                    latent_logits,
                    latent_action_tokens,
                    latent_vlm_key_values_downsample,
                    outputs_latent,
                    latent_action_dict,
                ) = self.latent_action_model(
                    videos,
                    vlm_key_values_downsample,
                    attention_mask,
                )
            elif latent_action_state is not None or latent_action_tokens is not None:
                # GS.INFO: do not use runtime data and dynamic const
                if self.in_compile:
                    action_model = self.latent_action_model.latent_action_expert
                    com_attention_mask = attention_mask.expand(action_model.tgt_len, -1)
                    com_attention_mask = torch.cat(
                        [com_attention_mask.to(action_model.basic_mask.dtype) * 0, action_model.basic_mask], dim=-1
                    )
                    _, latent_vlm_key_values_downsample = self.latent_action_model.latent_action_process(
                        latent_action_tokens,
                        latent_action_state,
                        vlm_key_values_downsample,
                        com_attention_mask,
                        latent=True,
                    )
                else:
                    _, latent_vlm_key_values_downsample = self.latent_action_model.latent_action_process(
                        latent_action_tokens,
                        latent_action_state,
                        vlm_key_values_downsample,
                        attention_mask,
                        latent=True,
                    )
            if self.phase == 2:
                if not return_dict:
                    output = (
                        (latent_logits,)
                        + outputs_latent[1:]
                        + (tuple(latent_action_dict.values()),)
                        + (latent_action_tokens,)
                    )
                    return ((latent_action_loss,) + output) if latent_action_loss is not None else output
                else:
                    return ActionModelOutputWithPast(
                        loss=latent_action_loss,
                        logits=latent_logits,
                        past_key_values=outputs_latent.past_key_values,
                        hidden_states=outputs_latent.hidden_states,
                        attentions=outputs_latent.attentions,
                    )

        if state_mask is not None:
            state_with_mask = torch.cat([state, state_mask], dim=2)
        else:
            state_with_mask = torch.cat([state], dim=2)
        if self.training:
            # Sample noise that we'll add to the actions
            noise = torch.randn(action_gts.shape, dtype=action_gts.dtype, device=action_gts.device)
            timesteps = torch.randint(0, self.num_train_timestamps, (B, 1), device=action_gts.device).long()
            timestep_tokens = self.time_embedder(timesteps)  # (B, 1, C)
            freq_tokens = self.freq_embedder(ctrl_freqs)  # (B, 1, C)
            noisy_action = self.noise_scheduler.add_noise(action_gts, noise, timesteps)  # (B, H, C)

            if action_mask is not None:
                action_mask = action_mask.expand(-1, noisy_action.shape[1], -1)
                action_with_mask = torch.cat([noisy_action, action_mask], dim=2)
                state_action_token = torch.cat([state_with_mask, action_with_mask], dim=1)
            else:
                state_action_token = torch.cat([state_with_mask, noisy_action], dim=1)
                state_action_token = torch.cat([state_action_token], dim=2)

            state_action_trajs = self.state_action_adaptor(state_action_token)
            state_action_trajs_w_tfps = torch.cat(
                [action_depth_embeds, timestep_tokens, freq_tokens, state_action_trajs], dim=1
            )  # (B, H+3, C) #bx33x1024
            if self.add_focus_module:
                focus_embeddings = self.focus_embeddings.weight.reshape(1, -1, timestep_tokens.shape[2])
                focus_embeddings = focus_embeddings.expand(timestep_tokens.shape[0], -1, -1)
                state_action_trajs_w_tfps = torch.cat([focus_embeddings, state_action_trajs_w_tfps], dim=1)
            if self.siglip is not None:
                state_action_trajs_w_tfps = torch.cat(
                    [vit_embeds, self.custom_embedding.repeat(vit_embeds.shape[0], 1, 1), state_action_trajs_w_tfps],
                    dim=1,
                )
            # print('----state_action_trajs_w_tfps',state_action_trajs_w_tfps.shape)

            if self.fast_slow is not None:
                # fast_noise = torch.randn(fast_action_gts.shape, dtype=fast_action_gts.dtype, device=fast_action_gts.device)
                fast_noise = noise
                # fast_timesteps = torch.randint(0, self.num_train_timestamps, (B, 1), device=fast_action_gts.device).long()
                fast_timesteps = timesteps
                fast_timestep_tokens = self.time_embedder(fast_timesteps)  # (B, 1, C)
                fast_freq_tokens = self.freq_embedder(fast_ctrl_freqs)  # (B, 1, C)
                fast_noisy_action = self.noise_scheduler.add_noise(fast_action_gts, fast_noise, fast_timesteps)  # (B, H, C)
                fast_state_action_token = torch.cat([fast_state, fast_noisy_action], dim=1)
                fast_state_action_token = torch.cat([fast_state_action_token], dim=2)
                
                fast_state_action_trajs = self.state_action_adaptor(fast_state_action_token)
                
                fast_state_action_trajs_w_tfps = torch.cat(
                    [action_depth_embeds, fast_timestep_tokens, fast_freq_tokens, fast_state_action_trajs], dim=1
                )  # (B, H+3, C) #bx33x1024
                # print('=====fast_state_action_trajs_w_tfps',fast_state_action_trajs_w_tfps.shape)
                if self.add_focus_module:
                    fast_focus_embeddings = self.focus_embeddings.weight.reshape(1, -1, fast_timestep_tokens.shape[2])
                    fast_focus_embeddings = fast_focus_embeddings.expand(fast_timestep_tokens.shape[0], -1, -1)
                    fast_state_action_trajs_w_tfps = torch.cat([fast_focus_embeddings, fast_state_action_trajs_w_tfps], dim=1)
                fast_vit_embeds = self.fast_linear(fast_vit_embeds)
                
                fast_state_action_trajs_w_tfps = torch.cat(
                    [fast_vit_embeds, self.fast_custom_embedding.repeat(fast_vit_embeds.shape[0], 1, 1), fast_state_action_trajs_w_tfps],
                    dim=1,) #bx871x1024
                # print('22222=====fast_state_action_trajs_w_tfps',fast_state_action_trajs_w_tfps.shape)
            # print(fast_vit_embeds.shape,fast_vit_embeds.dtype,tactile_feats.shape,tactile_feats.dtype) #torch.Size([1, 834, 1024]) torch.bfloat16 torch.Size([1, 784, 1024]) torch.bfloat16
            if self.use_tactile is not None:
                tactile_noise = noise
                # fast_timesteps = torch.randint(0, self.num_train_timestamps, (B, 1), device=fast_action_gts.device).long()
                tactile_timesteps = timesteps
                tactile_timestep_tokens = self.time_embedder(tactile_timesteps)  # (B, 1, C)
                tactile_freq_tokens = self.freq_embedder(tactile_ctrl_freqs)  # (B, 1, C)
                tactile_noisy_action = self.noise_scheduler.add_noise(tactile_action_gts, tactile_noise, tactile_timesteps)  # (B, H, C)
                tactile_state_action_token = torch.cat([tactile_state, tactile_noisy_action], dim=1)
                tactile_state_action_token = torch.cat([tactile_state_action_token], dim=2)
                
                tactile_state_action_trajs = self.state_action_adaptor(tactile_state_action_token)
                
                tactile_state_action_trajs_w_tfps = torch.cat(
                    [action_depth_embeds, tactile_timestep_tokens, tactile_freq_tokens, tactile_state_action_trajs], dim=1
                )  # (B, H+3, C) #bx33x1024
                # print('=====fast_state_action_trajs_w_tfps',fast_state_action_trajs_w_tfps.shape)
                if self.add_focus_module:
                    tactile_focus_embeddings = self.focus_embeddings.weight.reshape(1, -1, tactile_timestep_tokens.shape[2])
                    tactile_focus_embeddings = tactile_focus_embeddings.expand(tactile_timestep_tokens.shape[0], -1, -1)
                    tactile_state_action_trajs_w_tfps = torch.cat([tactile_focus_embeddings, tactile_state_action_trajs_w_tfps], dim=1)
                    
                
                tactile_state_action_trajs_w_tfps = torch.cat(
                    [tactile_vit_embeds, self.tactile_custom_embedding.repeat(tactile_vit_embeds.shape[0], 1, 1), tactile_state_action_trajs_w_tfps],
                    dim=1,) #bx871x1024
            # Action expert as diffusion head
            if self.enable_lam:
                vlm_key_values_downsample = latent_vlm_key_values_downsample
                attention_mask = torch.cat(
                    (
                        attention_mask,
                        torch.ones(B, latent_action_tokens.shape[-1], dtype=torch.bool, device=attention_mask.device),
                    ),
                    dim=1,
                )

            if self.fast_slow is not None and self.use_tactile is None:
                
                fast_outputs = self.action_model(fast_state_action_trajs_w_tfps, attention_mask, vlm_key_values_downsample)
                fast_state_action_output_tokens = fast_outputs[0]
                fast_action_output_tokens = fast_state_action_output_tokens[:, -self.pred_horizon :, ...]
                fast_action_logits = self.final_layer(fast_action_output_tokens)
                fast_action_loss = self.calc_action_diffusion_loss(action_logits=fast_action_logits, action_gts=fast_action_gts, 
                pred_type="sample")
                action_loss = fast_action_loss
                action_logits = fast_action_logits
            elif self.fast_slow is not None and self.use_tactile is not None:
                tactile_outputs = self.action_model(torch.cat([fast_state_action_trajs_w_tfps,tactile_state_action_trajs_w_tfps],dim=1), attention_mask, vlm_key_values_downsample)
                tactile_state_action_output_tokens = tactile_outputs[0]
                tactile_action_output_tokens = tactile_state_action_output_tokens[:, -self.pred_horizon :, ...]
                tactile_action_logits = self.final_layer(tactile_action_output_tokens)
                tactile_action_loss = self.calc_action_diffusion_loss(action_logits=tactile_action_logits, action_gts=tactile_action_gts, 
                pred_type="sample")
                action_loss = tactile_action_loss
                action_logits = tactile_action_logits

            else:
                
                outputs = self.action_model(state_action_trajs_w_tfps, attention_mask, vlm_key_values_downsample)
                state_action_output_tokens = outputs[0]
                action_output_tokens = state_action_output_tokens[:, -self.pred_horizon :, ...]
                action_logits = self.final_layer(action_output_tokens)

                # Calculate action mse loss using output action chunk
                action_loss = self.calc_action_diffusion_loss(
                    action_logits=action_logits,
                    action_gts=action_gts,
                    action_mask=action_mask,
                    pred_type="sample",
                )

        else:
            # Action expert as diffusion head
            if self.enable_lam:
                vlm_key_values_downsample = latent_vlm_key_values_downsample
                # ORCA.INFO: do not use mis dtype
                if self.in_compile:
                    attention_mask = torch.cat(
                        (attention_mask, torch.ones(B, 4, dtype=attention_mask.dtype, device=attention_mask.device)),
                        dim=1,
                    )
                else:
                    attention_mask = torch.cat(
                        (attention_mask, torch.ones(B, 4, dtype=torch.bool, device=attention_mask.device)), dim=1
                    )

            # state_with_mask = torch.cat([state], dim=2)
            if self.use_tactile is not None:
                action_logits,gating_score = self.condition_sample(
                    state_with_mask,
                    action_mask,
                    vlm_key_values_downsample,
                    attention_mask,
                    action_depth_embeds,
                    ctrl_freqs,
                    fast_vit_embeds = fast_vit_embeds,
                    tactile_vit_embeds = tactile_vit_embeds
                )
            else:
                action_logits = self.condition_sample(
                state_with_mask,
                action_mask,
                vlm_key_values_downsample,
                attention_mask,
                action_depth_embeds,
                ctrl_freqs,
                fast_vit_embeds = fast_vit_embeds,
            )
            if action_gts is not None:
                action_loss = self.calc_action_diffusion_loss(
                    action_logits=action_logits, action_gts=action_gts, pred_type="sample"
                )
            else:
                action_loss = torch.tensor(0.0, dtype=state.dtype, device=state.device)

        if not return_dict:
            output = (action_logits,vlm_key_values_downsample_temp,gating_score)
            return (action_loss,) + output if action_loss is not None else output

        return ActionModelOutputWithPast(
            loss=action_loss,
            logits=action_logits,
            labels=action_gts,
        )
