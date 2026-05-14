from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import Tensor
from transformers import T5EncoderModel, T5Tokenizer

from .blocks import SpatioTemporalTransformer, SpatioTransformer, VectorQuantizer, patchify, unpatchify


class LatentActionModel(nn.Module):
    """
    Latent action VQ-VAE.
    """

    def __init__(
        self,
        in_dim: int,
        model_dim: int,
        latent_dim: int,
        num_latents: int,
        patch_size: int,
        enc_blocks: int,
        dec_blocks: int,
        num_heads: int,
        dropout: float = 0.0,
        vq_beta: float = 0.25,
    ) -> None:
        super(LatentActionModel, self).__init__()
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        patch_token_dim = in_dim * patch_size**2
        self.vq_beta = vq_beta

        self.num_codes = 4
        self.action_latent = nn.Parameter(torch.empty(1, 1, self.num_codes, patch_token_dim))  # TODO: num of codes
        nn.init.uniform_(self.action_latent, a=-1, b=1)
        self.encoder = SpatioTemporalTransformer(
            in_dim=patch_token_dim,
            model_dim=model_dim,
            out_dim=latent_dim,
            num_blocks=enc_blocks,
            num_heads=num_heads,
            dropout=dropout,
            causal_temporal=True,
        )
        self.vq = VectorQuantizer(
            num_latents=num_latents,
            latent_dim=latent_dim,
            code_restart=True,
        )
        ## Decoder: Spatial Transformer
        self.patch_up = nn.Linear(patch_token_dim, model_dim)
        self.action_up = nn.Linear(latent_dim, model_dim)
        self.decoder = SpatioTransformer(
            in_dim=model_dim,
            model_dim=model_dim,
            out_dim=patch_token_dim,
            num_blocks=dec_blocks,
            num_heads=num_heads,
            dropout=dropout,
        )

    def vq_encode(self, videos: Tensor) -> Dict:
        # Preprocess videos
        B, T = videos.shape[:2]
        action_pad = self.action_latent.expand(B, T, -1, -1)
        videos = videos.to(action_pad.device)
        patches = patchify(videos, self.patch_size).to(dtype=torch.bfloat16)
        padded_patches = torch.cat([action_pad, patches], dim=2).to(dtype=torch.bfloat16)

        # Encode
        z = self.encoder(padded_patches)  # (B, T, 1+N, E)
        # Get latent action for all future frames
        z = z[:, 1:, : self.num_codes]  # (B, T-1, n, E)

        # Vector quantize
        z = z.reshape(B * (T - 1), self.num_codes, self.latent_dim)
        z_q, z, emb, indices = self.vq(z)
        z_q = z_q.reshape(B, T - 1, self.num_codes, self.latent_dim)
        return {"patches": patches, "z_q": z_q, "z": z, "emb": emb, "indices": indices}

    def forward(self, videos: Tensor) -> Dict:
        # Encode + VQ
        H, W = videos.shape[3:5]
        outputs = self.vq_encode(videos)
        video_patches = self.patch_up(outputs["patches"][:, :-1])
        action_patches = self.action_up(outputs["z_q"])
        video_action_patches = torch.cat([action_patches, video_patches], dim=2)

        del outputs["patches"]

        # Decode
        video_recon = self.decoder(video_action_patches)
        video_recon = video_recon[:, :, self.num_codes :]
        video_recon = F.sigmoid(video_recon)

        outputs.update({"recon": unpatchify(video_recon, self.patch_size, H, W)})
        return outputs

    @property
    def device(self):
        return next(self.parameters()).device


class ControlAwareLatentActionModel(nn.Module):
    """
    Latent action VQ-VAE.
    """

    def __init__(
        self,
        in_dim: int,
        model_dim: int,
        latent_dim: int,
        num_latents: int,
        patch_size: int,
        enc_blocks: int,
        dec_blocks: int,
        num_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super(ControlAwareLatentActionModel, self).__init__()
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        patch_token_dim = in_dim * patch_size**2

        self.num_codes = 4
        self.action_latent = nn.Parameter(torch.empty(1, 1, self.num_codes, patch_token_dim))
        nn.init.uniform_(self.action_latent, a=-1, b=1)
        self.encoder = SpatioTemporalTransformer(
            in_dim=patch_token_dim,
            model_dim=model_dim,
            out_dim=latent_dim,
            num_blocks=enc_blocks,
            num_heads=num_heads,
            dropout=dropout,
            causal_temporal=True,
            to_out=False,
        )

        self.to_codebook = nn.Linear(model_dim, latent_dim)
        self.vq = VectorQuantizer(
            num_latents=num_latents,
            latent_dim=latent_dim,
            code_restart=True,
        )
        ## Decoder: Spatial Transformer
        self.patch_up = nn.Linear(patch_token_dim, model_dim)
        self.action_up = nn.Linear(latent_dim, model_dim)
        self.decoder = SpatioTransformer(
            in_dim=model_dim,
            model_dim=model_dim,
            out_dim=patch_token_dim,
            num_blocks=dec_blocks,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Load T5 text encoder model
        self.text_encoder = T5EncoderModel.from_pretrained("/cpfs01/user/buqingwen/t5-small")
        self.text_encoder.requires_grad_(False)

        self.lang_proj = nn.Linear(512, model_dim)

        # Load T5 tokenizer
        self.tokenizer = T5Tokenizer.from_pretrained("/cpfs01/user/buqingwen/t5-small")

    def encode_text(self, lang: List):
        # Tokenize the batch with padding to the longest sequence
        encoding = self.tokenizer(lang, return_tensors="pt", padding=True).to(self.device)

        # Access the input IDs and attention masks
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        # Get encoder outputs
        with torch.no_grad():
            encoder_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)

        # Access the last hidden states
        last_hidden_states = encoder_outputs.last_hidden_state

        return last_hidden_states, attention_mask

    def vq_encode(self, videos: Tensor, lang_embed: Tensor = None, attention_mask: Tensor = None) -> Dict:
        # Preprocess videos
        B, T = videos.shape[:2]
        patches = patchify(videos, self.patch_size)
        action_pad = self.action_latent.expand(B, T, -1, -1)

        # Action latents as queries
        padded_patches = torch.cat([action_pad, patches], dim=2)

        # Encode
        z = self.encoder(padded_patches, lang_embed, attention_mask)  # (B, T, 1+N, E)

        # Get latent action for all future frames
        latent_action = self.to_codebook(z[:, 1:, : self.num_codes])  # (B, T-1, n, E)

        # Get action-irrelevant shortcut embeddings
        shortcut_emb = z[:, 1:, self.num_codes : self.num_codes + patches.shape[2]]

        # Get action-grounded lang embedding
        lang_emb = z[:, 1:, self.num_codes + patches.shape[2] :]

        # Vector quantize
        latent_action = latent_action.reshape(B * (T - 1), self.num_codes, self.latent_dim)
        z_q, z, emb, indices = self.vq(latent_action)
        z_q = z_q.reshape(B, T - 1, self.num_codes, self.latent_dim)
        return {
            "patches": patches,
            "z_q": z_q,
            "z": z,
            "emb": emb,
            "lang_emb": lang_emb,
            "indices": indices,
            "shortcut": shortcut_emb,
        }

    def forward(self, batch: Dict) -> Dict:
        B, T = batch["videos"].shape[:2]
        H, W = batch["videos"].shape[3:5]

        # Encode task instructions
        lang_embed, attention_mask = self.encode_text(batch["task_instruction"])
        lang_embed = self.lang_proj(lang_embed)
        attention_mask = torch.cat(
            [torch.ones((B, self.num_codes + (H // self.patch_size) ** 2)).to(self.device), attention_mask], dim=-1
        )

        # Encode
        outputs = self.vq_encode(
            batch["videos"], repeat(lang_embed, "b l d -> b T l d", T=T), attention_mask.repeat(T, 1)
        )
        video_patches = self.patch_up(outputs["patches"][:, :-1])  # + outputs['shortcut']
        action_patches = self.action_up(outputs["z_q"])
        video_action_patches = torch.cat([action_patches, video_patches], dim=2)

        del outputs["patches"]

        # Decode
        video_recon = self.decoder(video_action_patches, outputs["lang_emb"], attention_mask)
        video_recon = video_recon[:, :, self.num_codes : self.num_codes + (H // self.patch_size) ** 2]
        video_recon = F.sigmoid(video_recon)

        outputs.update({"recon": unpatchify(video_recon, self.patch_size, H, W)})
        return outputs

    @property
    def device(self):
        return next(self.parameters()).device
