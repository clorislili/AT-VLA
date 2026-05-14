import copy
from dataclasses import asdict

from transformers import Dinov2Config
from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

from internvl_chat.internvl.model.internlm2.configuration_internlm2 import InternLM2Config
from internvl_chat.internvl.model.internvl_chat.configuration_intern_vit import InternVisionConfig
from internvl_chat.internvl.model.latent_action_model.configuration_lam import Lam_Config
from internvl_chat.internvl.model.siglip.configuration_siglip import SiglipConfig
from internvl_chat.internvl.model.siglip.modeling_siglip import SiglipModel
from internvl_chat.internvl.model.siglip.processing_siglip import SiglipProcessor

from .configuration_action_expert import ActionExpertConfig, LatentActionExpertConfig

logger = logging.get_logger(__name__)


class Pi0ModelConfig(PretrainedConfig):
    model_type = "pi0"
    is_composition = True

    def __init__(
        self,
        vision_config=None,
        llm_config=None,
        action_config=None,  # final config
        latent_action_config=None,  # mediate config
        dinov2_config=None,
        lam_config=None,
        noise_schedular_config=None,
        extra_vision_config=None,
        use_backbone_lora=0,
        use_llm_lora=0,
        pad2square=False,
        select_layer=-1,
        force_image_size=None,
        downsample_ratio=0.5,
        template=None,
        dynamic_image_size=False,
        use_thumbnail=False,
        ps_version="v1",
        min_dynamic_patch=1,
        max_dynamic_patch=6,
        training_phase=None,
        depth_config=None,
        action_vision_model_path=None,
        siglip_down_sample_ratio=0.5,
        add_focus_module=False,
        extra_vision_encoder_path=None,
        use_action_mask=False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if vision_config is None:
            vision_config = {}
            logger.info("vision_config is None. Initializing the InternVisionConfig with default values.")

        if llm_config is None:
            llm_config = {}
            logger.info("llm_config is None. Initializing the LlamaConfig config with default values (`LlamaConfig`).")

        if action_config is None:
            action_config = {}
            logger.info(
                "action_config is None. Initializing the LlamaConfig(Action Expert) config with default values (`LlamaConfig`)."
            )

        if latent_action_config is None:
            latent_action_config = {}
            logger.info(
                "action_config is None. Initializing the LlamaConfig(mediate Action Expert) config with default values (`LlamaConfig`)."
            )

        if lam_config is None:
            lam_config = {}
            logger.info("lam_config is None.")

        if dinov2_config is None:
            dinov2_config = {}
            logger.info("lam_config is None. Initializing the Dinov2Config with default values.")

        if noise_schedular_config is None:
            noise_schedular_config = {}
            logger.info("noise_schedular_config is None. Initializing the Schedulur config with `None`.")

        if extra_vision_config is None:
            extra_vision_config = {}
            logger.info("extra_vision_config is None. Initializing the Siglipconfig with `None`.")

        self.vision_config = InternVisionConfig(**vision_config)
        self.extra_vision_config = SiglipConfig(**extra_vision_config)
        try:
            if "InternLM2ForCausalLM" in llm_config["architectures"][0]:
                self.llm_config = InternLM2Config(**llm_config)
        except:
            self.llm_config = InternLM2Config()
        try:
            if action_config["architectures"][0] == "ActionExpertModel":
                self.action_config = ActionExpertConfig(**action_config)
        except:
            self.action_config = ActionExpertConfig()
        try:
            if latent_action_config["architectures"][0] == "ActionExpertModel":
                self.latent_action_config = LatentActionExpertConfig(**latent_action_config)
        except:
            self.latent_action_config = LatentActionExpertConfig()
        try:
            if lam_config["architectures"][0] == "lam":
                self.lam_config = Lam_Config(**lam_config)
        except:
            self.lam_config = Lam_Config()
        try:
            if dinov2_config["architectures"][0] == "Dinov2Model":
                self.dinov2_config = Dinov2Config(**lam_config)
        except:
            self.dinov2_config = Dinov2Config()
            self.dinov2_config.image_size = 518
            self.dinov2_config.patch_size = 14
            self.dinov2_config.torch_dtype = "float32"

        self.noise_schedular_config = noise_schedular_config
        self.use_backbone_lora = use_backbone_lora
        self.use_llm_lora = use_llm_lora
        self.pad2square = pad2square
        self.select_layer = select_layer
        self.force_image_size = force_image_size
        self.downsample_ratio = downsample_ratio
        self.template = template
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.ps_version = ps_version  # pixel shuffle version
        self.min_dynamic_patch = min_dynamic_patch
        self.max_dynamic_patch = max_dynamic_patch
        self.training_phase = training_phase
        self.depth_config = depth_config
        self.action_vision_model_path = action_vision_model_path

        self.siglip_down_sample_ratio = siglip_down_sample_ratio
        self.add_focus_module = add_focus_module
        self.extra_vision_encoder_path = extra_vision_encoder_path
        self.use_action_mask = use_action_mask

        logger.info(f"vision_select_layer: {self.select_layer}")
        logger.info(f"ps_version: {self.ps_version}")
        logger.info(f"min_dynamic_patch: {self.min_dynamic_patch}")
        logger.info(f"max_dynamic_patch: {self.max_dynamic_patch}")

    def to_dict(self):
        """
        Serializes this instance to a Python dictionary. Override the default [`~PretrainedConfig.to_dict`].

        Returns:
            `Dict[str, any]`: Dictionary of all the attributes that make up this configuration instance,
        """
        output = copy.deepcopy(self.__dict__)
        output["vision_config"] = self.vision_config.to_dict()
        output["llm_config"] = self.llm_config.to_dict()
        output["action_config"] = self.action_config.to_dict()
        output["latent_action_config"] = self.latent_action_config.to_dict()
        output["dinov2_config"] = self.dinov2_config.to_dict()
        output["lam_config"] = self.lam_config.to_dict()
        output["extra_vision_config"] = self.extra_vision_config.to_dict()
        output["model_type"] = self.__class__.model_type
        output["use_backbone_lora"] = self.use_backbone_lora
        output["use_llm_lora"] = self.use_llm_lora
        output["pad2square"] = self.pad2square
        output["select_layer"] = self.select_layer
        output["force_image_size"] = self.force_image_size
        output["downsample_ratio"] = self.downsample_ratio
        output["template"] = self.template
        output["dynamic_image_size"] = self.dynamic_image_size
        output["use_thumbnail"] = self.use_thumbnail
        output["ps_version"] = self.ps_version
        output["min_dynamic_patch"] = self.min_dynamic_patch
        output["max_dynamic_patch"] = self.max_dynamic_patch
        output["siglip_down_sample_ratio"] = self.siglip_down_sample_ratio
        output["add_focus_module"] = self.add_focus_module
        output["extra_vision_encoder_path"] = self.extra_vision_encoder_path
        output["use_action_mask"] = self.use_action_mask

        return output
