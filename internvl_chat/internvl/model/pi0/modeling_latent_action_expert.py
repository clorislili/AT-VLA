import os
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from timm.models.vision_transformer import Mlp
from torch import nn
from torch.nn import CrossEntropyLoss

from internvl_chat.internvl.model.internlm2.modeling_internlm2 import InternLM2RMSNorm
from internvl_chat.internvl.model.latent_action_model import LatentActionModel
from internvl_chat.internvl.model.pi0.modeling_action_expert import ActionExpertModel, ActionExpertPretrainedModel

from .configuration_action_expert import ActionExpertConfig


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


class LatentActionExpertModel(ActionExpertPretrainedModel):
    """Action Expert model based on InternLM2, the main difference is as follows:
    - hidden dim and intermediate dim shrinks to the half of original InternLM2-2B
    - text embedding layer replaced by action projection layers, converting action into hiddent states
    - initial action token initialized as noisy action tokens instead of input tokens
    - each docoder layer accepts kv states from corresponding LLM layer, and used as condition token for action
      generation
    - add new linear projector to squeeze kv states dim to align with action hidden states dim
    - causal mask for VLM tokens `I`, robotic states `q` and action tokens `a`
    """

    # _auto_class = "AutoModel"

    def __init__(
        self,
        action_head_dim: int,
        real_action_config: ActionExpertConfig,
        latent_action_config: ActionExpertConfig,
        torch_dtype=torch.bfloat16,
        in_compile: bool = False,
    ):
        super().__init__(real_action_config)
        self.torch_dtype = torch_dtype

        # load lam model
        self.load_lam_model(real_action_config)

        # GS.INFO: set in_compile
        self.in_compile = in_compile
        if in_compile:
            self.latent_action_expert = ActionExpertModel(latent_action_config, in_compile=in_compile, tgt_len=4)
        else:
            self.latent_action_expert = ActionExpertModel._from_config(
                latent_action_config, torch_dtype=self.torch_dtype
            )

        latent_action_hidden_size = latent_action_config.hidden_size
        self.latent_action_dim = latent_action_config.action_dim
        self.latent_action_head_dim = latent_action_hidden_size // latent_action_config.num_attention_heads

        self.latent_k_proj_layers = nn.ModuleList(
            [
                nn.Linear(self.latent_action_head_dim, action_head_dim, dtype=self.torch_dtype)
                for _ in range(real_action_config.llm_config.num_hidden_layers)
            ]
        )
        self.latent_v_proj_layers = nn.ModuleList(
            [
                nn.Linear(self.latent_action_head_dim, action_head_dim, dtype=self.torch_dtype)
                for _ in range(real_action_config.llm_config.num_hidden_layers)
            ]
        )

        self.latent_num_labels = latent_action_config.vocab_size
        self.score = nn.Linear(latent_action_hidden_size, self.latent_num_labels, bias=False)
        self.latent_final_layer = FinalLayer(latent_action_hidden_size, self.latent_action_dim).to(self.torch_dtype)
        self.if_latent_diffusion = latent_action_config.diffusion
        self.latent_state_action_adaptor = nn.Sequential(  # 1 -- > 1024 / 128 -- > 1024
            nn.Linear(latent_action_config.action_dim, latent_action_config.hidden_size, dtype=self.torch_dtype),
            nn.GELU(approximate="tanh"),
            nn.Linear(latent_action_config.hidden_size, latent_action_config.hidden_size, dtype=self.torch_dtype),
            nn.GELU(approximate="tanh"),
            nn.Linear(latent_action_config.hidden_size, latent_action_config.hidden_size, dtype=self.torch_dtype),
        )

    def load_lam_model(self, config):
        lam_config = config.lam_config
        self.lam_model = LatentActionModel(
            in_dim=3,
            model_dim=lam_config.lam_model_dim,
            latent_dim=lam_config.lam_latent_dim,
            num_latents=lam_config.lam_num_latents,
            patch_size=lam_config.lam_patch_size,
            enc_blocks=lam_config.lam_enc_blocks,
            dec_blocks=lam_config.lam_dec_blocks,
            num_heads=lam_config.lam_num_heads,
            dropout=0,
        )

        if hasattr(config, "ckpt_path"):
            ckpt_path = lam_config.ckpt_path
            new_ckpt = {}
            for filename in os.listdir(ckpt_path):
                if filename.endswith(".safetensors"):
                    file_path = os.path.join(ckpt_path, filename)
                    new_ckpt.update(load_file(file_path))
            self.lam_model.load_state_dict(new_ckpt, strict=True)

        self.lam_model.to(self.torch_dtype)
        self.lam_model.eval()

    def diffusion_action_process(
        self,
        action_gts: torch.Tensor = None,
        ctrl_freqs: int = None,
        state: torch.Tensor = None,
        vlm_key_values_downsample: Optional[list] = None,
        attention_mask: Optional[torch.Tensor] = None,
        latent=False,
    ):
        if latent:
            raise ValueError("Not compatible with latent diffusion")
        # Sample noise that we'll add to the actions
        else:
            noise = torch.randn(
                action_gts.shape, dtype=action_gts.dtype, device=action_gts.device
            )  # torch.Size([12, 30, 7])
            B = noise.shape[0]
            timesteps = torch.randint(
                0, self.num_train_timestamps, (B, 1), device=action_gts.device
            ).long()  # torch.Size([12, 1])
            timestep_tokens = self.time_embedder(timesteps)  # (B, 1, C)
            freq_tokens = self.freq_embedder(ctrl_freqs)  # (B, 1, C)
            noisy_action = self.noise_scheduler.add_noise(action_gts, noise, timesteps)  # (B, H, C)
            state_action_token = torch.cat([state, noisy_action], dim=1)  # torch.Size([12, 1, 7])
            state_action_trajs = self.state_action_adaptor(state_action_token)  # torch.Size([12, 31, 1024])
            state_action_trajs_w_tfps = torch.cat(
                [timestep_tokens, freq_tokens, state_action_trajs], dim=1
            )  # (B, H+3, C)

            # Action expert as diffusion head
            outputs = self.action_model(state_action_trajs_w_tfps, vlm_key_values_downsample, attention_mask)
        return outputs

    def normal_action_process(
        self,
        action_gts: torch.Tensor = None,
        state: torch.Tensor = None,
        vlm_key_values_downsample: Optional[list] = None,
        attention_mask: Optional[torch.Tensor] = None,
        latent=True,
    ):

        # initialization
        if len(action_gts.shape) == 2:
            H = action_gts.shape[1]  # if continuous [B, 4, 128]
        elif len(action_gts.shape) == 1:
            H = action_gts.shape[0]
        else:
            raise NotImplementedError(f"Not support action shape {action_gts.shape}")
        action = torch.cat([state] * H, dim=1)  # if continuous [B, 4, 128]
        if latent:
            state_action_trajs = self.latent_state_action_adaptor(action)  # torch.Size([12, H, 1024])
            outputs = self.latent_action_model(state_action_trajs, vlm_key_values_downsample, attention_mask)
            vlm_key_values = (
                outputs.past_key_values
            )  # kv_cache(multi_head) of each decoder layer why there a layer of 25

            # Project vlm kv_cache head dim into action expert head dim
            latent_vlm_key_values_downsample = []
            for vlm_key_value, k_proj, v_proj in zip(
                vlm_key_values, self.latent_k_proj_layers, self.latent_v_proj_layers
            ):
                latent_vlm_key_values_downsample.append((k_proj(vlm_key_value[0]), v_proj(vlm_key_value[1])))
            return outputs, latent_vlm_key_values_downsample

        else:
            state_action_trajs = self.state_action_adaptor(action)  # torch.Size([12, H, 1024])
            outputs = self.action_model(state_action_trajs, vlm_key_values_downsample, attention_mask)

            return outputs, None

    @torch.no_grad()
    def normal_inference(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_flags: Optional[torch.LongTensor] = None,
    ):
        """
        pixel_values.shape
        torch.Size([6, 3, 448, 448])
        input_ids.shape
        torch.Size([1, 1603])
        attention_mask.shape
        torch.Size([1, 1603])
        """
        vlm_key_values_downsample, B = self.common_process(
            pixel_values, input_ids, attention_mask, position_ids, image_flags, True
        )

        H = self.action_dim
        action = torch.ones((1, 4, H), dtype=torch.bfloat16) * -1  # [1. 4. 128]
        action = action.to(pixel_values.device)
        action_adapted = self.state_action_adaptor(action)
        model_output = self.action_model(action_adapted, vlm_key_values_downsample, attention_mask)
        state_action_output_tokens = model_output[0]
        action_output_tokens = state_action_output_tokens
        action_logits = self.final_layer(action_output_tokens)
        return action_logits

    @torch.no_grad()
    def normal_inference_descrete(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_flags: Optional[torch.LongTensor] = None,
    ):
        """
        pixel_values.shape
        torch.Size([6, 3, 448, 448])
        input_ids.shape
        torch.Size([1, 1603])
        attention_mask.shape
        torch.Size([1, 1603])
        """
        vlm_key_values_downsample, B = self.common_process(
            pixel_values, input_ids, attention_mask, position_ids, image_flags, True
        )

        H = self.action_dim
        action = torch.ones((1, 4, H), dtype=torch.bfloat16) * -1  # [1. 4. 128]
        action = action.to(pixel_values.device)
        action_adapted = self.state_action_adaptor(action)
        model_output = self.action_model(action_adapted, vlm_key_values_downsample, attention_mask)
        action_output_tokens = model_output[0]
        logits = self.score(action_output_tokens)
        logits_reshaped = logits.view(-1, self.num_labels)
        predicted_indices = torch.argmax(logits_reshaped, dim=1)
        return logits, predicted_indices

    def latent_action_process(
        self,
        action_gts: torch.Tensor = None,
        state: torch.Tensor = None,
        vlm_key_values_downsample: Optional[list] = None,
        attention_mask: Optional[torch.Tensor] = None,
        latent=True,
    ):
        # initialization
        if len(action_gts.shape) == 2:
            H = action_gts.shape[1]  # if continuous [B, 4, 128]
        elif len(action_gts.shape) == 1:
            H = action_gts.shape[0]
        else:
            raise NotImplementedError(f"Not support action shape {action_gts.shape}")

        action = torch.cat([state] * H, dim=1)  # if continuous [B, 4, 128]

        state_action_trajs = self.latent_state_action_adaptor(action)  # torch.Size([12, H, 1024])
        outputs = self.latent_action_expert(state_action_trajs, attention_mask, vlm_key_values_downsample)
        # ORCA.INFO: torch dynamo can not capture tuple(tuple) struct
        if self.latent_action_expert.in_compile:
            vlm_key_values = [(outputs[i], outputs[i + 1]) for i in range(1, len(outputs), 2)]
            latent_vlm_key_values_downsample = []
            for vlm_key_value, k_proj, v_proj in zip(
                vlm_key_values, self.latent_k_proj_layers, self.latent_v_proj_layers
            ):
                latent_vlm_key_values_downsample.append((k_proj(vlm_key_value[0]), v_proj(vlm_key_value[1])))
        else:
            vlm_key_values = (
                outputs.past_key_values
            )  # kv_cache(multi_head) of each decoder layer why there a layer of 25

            # Project vlm kv_cache head dim into action expert head dim
            latent_vlm_key_values_downsample = []
            for vlm_key_value, k_proj, v_proj in zip(
                vlm_key_values, self.latent_k_proj_layers, self.latent_v_proj_layers
            ):
                latent_vlm_key_values_downsample.append((k_proj(vlm_key_value[0]), v_proj(vlm_key_value[1])))
        return outputs, latent_vlm_key_values_downsample

    def calc_action_diffusion_loss(
        self,
        action_logits: torch.FloatTensor,
        action_gts: Optional[torch.Tensor] = None,
        noise: Optional[torch.FloatTensor] = None,
        pred_type: str = "sample",
    ) -> torch.Tensor:
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = action_gts
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")
        loss = F.mse_loss(action_logits, target)
        return loss

    def calc_action_discrete_loss(self, logits, action_gts, vocab_size):
        action_loss = CrossEntropyLoss()(logits.view(-1, vocab_size), action_gts.view(-1))
        return action_loss

    def compute_latent_action_loss(self, latent_action_tokens, outputs_latent):
        action_output_tokens = outputs_latent[0]
        if not self.if_latent_diffusion:  # SHOULD BE IF DISCRETE
            logits = self.score(action_output_tokens)  # B, 4, 1024 ---> B, 4, 32
            latent_action_tokens = latent_action_tokens.to(logits.device)
            latent_action_loss = self.calc_action_discrete_loss(
                logits, latent_action_tokens, self.config.latent_action_config.vocab_size
            )
        else:
            logits = self.latent_final_layer(action_output_tokens)  # B， 30, 7 probability distribution
            # Calculate action mse loss using output action chunk
            latent_action_loss = self.calc_action_diffusion_loss(
                action_logits=logits, action_gts=latent_action_tokens, pred_type="sample"
            )

        return logits, latent_action_loss

    def forward(
        self,
        # action related inputs
        videos: torch.FloatTensor,
        # vlm related inputs
        vlm_key_values_downsample: Tuple[Tuple[torch.FloatTensor]] = None,
        attention_mask: torch.Tensor = None,
        return_dict: Optional[bool] = None,
    ):
        latent_action_dict = self.lam_model.vq_encode(videos)
        B = videos.shape[0]
        if not self.if_latent_diffusion:
            latent_action_tokens = latent_action_dict["indices"].squeeze().to(self.lam_model.device)  # b, 4
            latent_state = torch.ones((B, 1, 1), dtype=torch.bfloat16, device=self.lam_model.device) * -1
        else:
            latent_action_tokens = latent_action_dict["z"].squeeze().to(self.lam_model.device)  # B, 4, 128
            latent_state = (
                torch.ones((B, 1, latent_action_tokens.shape[-1]), dtype=torch.bfloat16, device=self.lam_model.device)
                * -1
            )

        outputs_latent, latent_vlm_key_values_downsample = self.latent_action_process(
            latent_action_tokens, latent_state, vlm_key_values_downsample, attention_mask, latent=True
        )  # torch.Size([12, 8, 1625, 64])

        logits, latent_action_loss = self.compute_latent_action_loss(latent_action_tokens, outputs_latent)

        return (
            latent_action_loss,
            logits,
            latent_action_tokens,
            latent_vlm_key_values_downsample,
            outputs_latent,
            latent_action_dict,
        )
