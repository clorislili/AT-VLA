"""Lam model configuration"""

from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)

ACTIONEXPERT_PRETRAINED_CONFIG_ARCHIVE_MAP = {}


# Modified from transformers.model.llama.configuration_llama.LlamaConfig
class Lam_Config(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`lam model`].
    It is used to instantiate an lam model according to the specified arguments, defining the model
    architecture.
    """

    model_type = "lam"
    _auto_class = "AutoConfig"

    def __init__(  # pylint: disable=W0102
        self,
        lam_in_dim=3,
        lam_model_dim=1024,
        lam_latent_dim=128,
        lam_num_latents=32,
        lam_patch_size=8,
        lam_enc_blocks=8,
        lam_dec_blocks=8,
        lam_num_heads=8,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.lam_in_dim = lam_in_dim
        self.lam_model_dim = lam_model_dim
        self.lam_latent_dim = lam_latent_dim
        self.lam_num_latents = lam_num_latents
        self.lam_patch_size = lam_patch_size
        self.lam_enc_blocks = lam_enc_blocks
        self.lam_dec_blocks = lam_dec_blocks
        self.lam_num_heads = lam_num_heads
