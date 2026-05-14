import json
import logging
import os
import pickle
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import draccus
import json_numpy
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from PIL import Image
from torchvision.transforms import v2 as TVT2
from transformers import AutoTokenizer

from transformers.modeling_utils import load_sharded_checkpoint
from transformers.utils import logging as hf_logging
import sys
import os

sys.path.insert(0, os.getcwd())
print('current working directory: ', os.getcwd())


import random
from internvl_chat.internvl.model.pi0 import Pi0Model, Pi0ModelConfig

from internvl_chat.internvl.train.constants import IMG_CONTEXT_TOKEN, IMG_END_TOKEN, IMG_START_TOKEN

from internvl_chat.internvl.train.dataset import build_transform, dynamic_preprocess, get_conv_template

torch.set_printoptions(sci_mode=False, precision=5)
json_numpy.patch()
logger = hf_logging.get_logger("Alpha1Server")

# Suppress long "Some weights ... were not used when initializing Pi0Model" lines from modeling_utils.
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)


class Alpha1Infer:
    def __init__(
        self,
        model_name_or_path: Union[str, Path],
        session_length: int = 4096,
        image_size: int = 448,
        down_sample_ratio: float = 0.5,
        patch_size: int = 14,
        ctrl_freq: int = 30,
        dynamic_image_size: bool = False,
        verbose: bool = False,
        action_mode: str = None,
        strict_load: bool = True,
    ) -> Path:
        """
        A simple server for OpenVLA models; exposes `/act` to predict an action for a given image + instruction.
            => Takes in {"image": np.ndarray, "instruction": str, "unnorm_key": Optional[str]}
            => Returns  {"action": np.ndarray}
        """
        self.model_name_or_path = model_name_or_path
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self.session_length = session_length
        self.image_size = image_size
        self.patch_size = patch_size
        self.downsample_ratio = down_sample_ratio
        self.num_image_token: int = int((image_size // patch_size) ** 2 * (down_sample_ratio**2))
        self.ctrl_freq = ctrl_freq
        self.dynamic_image_size = dynamic_image_size
        self.verbose = verbose
        self.action_mode = action_mode

        # Load Pi0 Model using HF AutoClasses
        
        self.config = Pi0ModelConfig.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
            ignore_mismatched_sizes=False,
        )

        # Check model type
        index_path = os.path.join(self.model_name_or_path, "model.safetensors.index.json")
        self.use_depth = False
        self.use_gem2 = False
        self.use_siglip = False

        # Check if the index file exists
        if os.path.exists(index_path):
            # Load the index json
            with open(index_path, "r") as f:
                model_index_data = json.load(f)

            for module_name in model_index_data["weight_map"]:
                if not self.use_depth and (
                    "action_vision_model" in str(module_name) or "action_point_model" in str(module_name)
                ):
                    self.use_depth = True
                    logger.warning("Found action_vision_model or action_point_model, setting use_depth=True")

                if not self.use_gem2 and "latent_action_model" in str(module_name):
                    self.use_gem2 = True
                    logger.warning("Found latent_action_model, setting use_gem2=True")

                if not self.use_siglip and "siglip" in str(module_name):
                    self.use_siglip = True
                    logger.warning("Found siglip, setting use_siglip=True")

        assert not (self.use_siglip and self.use_depth)

        self.pi0 = Pi0Model.from_pretrained(
            self.model_name_or_path,
            config=self.config,
            trust_remote_code=False,
            fast_slow=True,
            use_tactile='forceresultant',
        )
        load_sharded_checkpoint(
            model=self.pi0,
            folder=self.model_name_or_path,
            strict=False,
            prefer_safe=True,
        )

        self.pi0.to(torch.bfloat16).to(self.device)
        self.pi0.eval()
        self.img_transform = build_transform(is_train=False, input_size=image_size, pad2square=False)
        self.load_text_tokenzier()

    def load_text_tokenzier(self):
        self.text_tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,add_eos_token=False, trust_remote_code=True, use_fast=False
        )
        self.text_tokenizer.tokenizer_path = self.model_name_or_path
        self.text_tokenizer.model_max_length = self.session_length
        img_context_token_id = self.text_tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.pi0.img_context_token_id = img_context_token_id

    
    def make_conversation(self, conversation_type, prompt_dict):
        if conversation_type == 0:
            return f"What action should the robot take to {prompt_dict['job_description']}?"
        elif conversation_type == 1:
            random_num = random.random()
            if random_num < 0.33:
                return f"What action should the robot take to {prompt_dict['job_description']}?"
            elif random_num < 0.66:
                return f"The robot is performing the step of {prompt_dict['sub_job_description']}."
            else:
                return f"What action should the robot take to {prompt_dict['job_description']}? The robot is performing the step of {prompt_dict['sub_job_description']}."
        else:
            logger.error(f"Conversation Type {conversation_type} is not implemented.")
            raise NotImplementedError()

    def gen_pixel_values(
        self,
        cam_tensor_head_top_np: np.ndarray,
        cam_tensor_wrist_right_np: np.ndarray,
        cam_tensor_wrist_left_np: np.ndarray,
        fast_cam_tensor_head_top_np: np.ndarray,
        fast_cam_tensor_wrist_right_np: np.ndarray,
        fast_cam_tensor_wrist_left_np: np.ndarray,
    ):
        """Generate pixel values for VLM inputs.

        Args:
            cam_tensor_head_top_np(np.ndarray), [H, W, C]
            cam_tensor_wrist_right_np(np.ndarray), [H, W, C]
        """
        cam_PIL_head_top = TVT2.ToPILImage()(torch.tensor(cam_tensor_head_top_np))
        cam_PIL_wrist_right = TVT2.ToPILImage()(torch.tensor(cam_tensor_wrist_right_np))
        cam_PIL_wrist_left = TVT2.ToPILImage()(torch.tensor(cam_tensor_wrist_left_np))
        if self.dynamic_image_size:
            head_image_patches = dynamic_preprocess(
                image=cam_PIL_head_top, image_size=self.image_size, use_thumbnail=True
            )
            right_image_patches = dynamic_preprocess(
                image=cam_PIL_wrist_right, image_size=self.image_size, use_thumbnail=True
            )
            left_image_patches = dynamic_preprocess(
                image=cam_PIL_wrist_left, image_size=self.image_size, use_thumbnail=True
            )
        else:
            head_image_patches = [cam_PIL_head_top]
            right_image_patches = [cam_PIL_wrist_right]
            left_image_patches = [cam_PIL_wrist_left]

        fast_cam_PIL_head_top = TVT2.ToPILImage()(torch.tensor(fast_cam_tensor_head_top_np))
        fast_cam_PIL_wrist_right = TVT2.ToPILImage()(torch.tensor(fast_cam_tensor_wrist_right_np))
        fast_cam_PIL_wrist_left = TVT2.ToPILImage()(torch.tensor(fast_cam_tensor_wrist_left_np))
        if self.dynamic_image_size:
            fast_head_image_patches = dynamic_preprocess(
                image=fast_cam_PIL_head_top, image_size=self.image_size, use_thumbnail=True
            )
            fast_right_image_patches = dynamic_preprocess(
                image=fast_cam_PIL_wrist_right, image_size=self.image_size, use_thumbnail=True
            )
            fast_left_image_patches = dynamic_preprocess(
                image=fast_cam_PIL_wrist_left, image_size=self.image_size, use_thumbnail=True
            )
        else:
            fast_head_image_patches = [fast_cam_PIL_head_top]
            fast_right_image_patches = [fast_cam_PIL_wrist_right]
            fast_left_image_patches = [fast_cam_PIL_wrist_left]

        images = head_image_patches + right_image_patches + left_image_patches + fast_head_image_patches + fast_right_image_patches + fast_left_image_patches
        num_tiles = [len(head_image_patches), len(right_image_patches), len(left_image_patches)]
        num_image_tokens = [self.num_image_token * num_tile for num_tile in num_tiles]
        pixel_values = [self.img_transform(image) for image in images]
        pixel_values = torch.stack(pixel_values).to(torch.bfloat16).cuda()
        image_flags = torch.tensor([1] * pixel_values.size(0), dtype=torch.long, device=pixel_values.device)
        return pixel_values, num_image_tokens, image_flags

    def gen_input_ids(self, prompt_dict: dict, pixel_values: torch.Tensor, num_image_tokens: List[int]):
        if pixel_values is not None:
            img_prefix_num = 0  # instruction.count("<image>")
            prompt_str = self.make_conversation(prompt_dict["conversation_type"], prompt_dict)
            instruction = f"{'<image>'*(pixel_values.shape[0] - img_prefix_num)}{prompt_str}"
        template = get_conv_template("internlm2-chat")
        template.system_message = template.system_message

        template.append_message(template.roles[0], instruction)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()

        if self.verbose and pixel_values is not None:
            image_bs = pixel_values.shape[0]
            logger.info(f"dynamic ViT batch size: {image_bs}")

        for num_image_token in num_image_tokens:
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_image_token + IMG_END_TOKEN
            query = query.replace("<image>", image_tokens, 1)

        model_inputs = self.text_tokenizer(query, return_tensors="pt")
        input_ids = model_inputs["input_ids"].cuda()
        attention_mask = model_inputs["attention_mask"].cuda()
        # create position_ids on the fly
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        return input_ids, attention_mask, position_ids

    def predict_action(self, payload: Dict[str, Any]) -> str:
        # Parse payload components
        cam_tensor_head_top_np = np.array(payload["cam_tensor_head_top"], dtype=np.uint8)
        cam_tensor_wrist_right_np = np.array(payload["cam_tensor_wrist_right"], dtype=np.uint8)
        cam_tensor_wrist_left_np = np.array(payload["cam_tensor_wrist_left"], dtype=np.uint8)
        fast_cam_tensor_head_top_np = np.array(payload["fast_cam_tensor_head_top"], dtype=np.uint8)
        fast_cam_tensor_wrist_right_np = np.array(payload["fast_cam_tensor_wrist_right"], dtype=np.uint8)
        fast_cam_tensor_wrist_left_np = np.array(payload["fast_cam_tensor_wrist_left"], dtype=np.uint8)

        
        

        pixel_values, num_image_tokens, image_flags = self.gen_pixel_values(
            cam_tensor_head_top_np, cam_tensor_wrist_right_np, cam_tensor_wrist_left_np, fast_cam_tensor_head_top_np, fast_cam_tensor_wrist_right_np, fast_cam_tensor_wrist_left_np
        )
        input_ids, attention_mask, position_ids = self.gen_input_ids(
            payload["instruction"], pixel_values, num_image_tokens
        )
        if self.use_depth and "depth_dict" not in payload:
            raise ValueError("Depth dict input is required but no depth image input is currently being received!")
        if not self.use_depth and "depth_dict" in payload:
            logger.warning("The model does not support depth images but a depth dict was input.")
        # Run Pi0 Inference
        start_time = time.time()
        device = pixel_values.device
        with torch.no_grad():
            action = self.pi0(
                pixel_values=pixel_values,
                depth_values=(
                    torch.tensor(payload["depth_values"], dtype=torch.bfloat16, device=device).unsqueeze(0)
                    if payload["depth_values"] is not None
                    else None
                ),
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                image_flags=image_flags,
                state=torch.from_numpy(np.array(payload["state"])).to(dtype=torch.bfloat16, device=device).unsqueeze(0),
                fast_state=torch.from_numpy(np.array(payload["fast_state"])).to(dtype=torch.bfloat16, device=device).unsqueeze(0),
                tactile_value=torch.from_numpy(np.array(payload["tactile_value"])).to(dtype=torch.bfloat16, device=device).unsqueeze(0),
                latent_action_state=(
                    torch.ones((1, 1, 1), dtype=torch.bfloat16, device=device) * -1 if self.use_gem2 else None
                ),
                latent_action_tokens=(
                    torch.zeros((1, 4), dtype=torch.bfloat16, device=device) if self.use_gem2 else None
                ),
                ctrl_freqs=torch.ones((1, 1), dtype=torch.bfloat16, device=device) * self.ctrl_freq,
            )
        end_time = time.time()  # record the end time
        elapsed_time = (end_time - start_time) * 1000  # calculate the runtime and convert to ms unit
        return action[1]


# === Server Interface ===
class Alpha1Server:
    def __init__(
        self,
        model_name_or_path: Union[str, Path],
        session_length: int = 4096,
        image_size: int = 448,
        down_sample_ratio: float = 0.5,
        patch_size: int = 14,
        ctrl_freq: int = 30,
        dynamic_image_size: bool = False,
        verbose: bool = False,
        action_mode: str = None,
        strict_load: bool = True,
    ) -> Path:
        """
        A simple server for Alpha1 models; exposes `/act` to predict an action for a given image + instruction.
            => Takes in {"image": np.ndarray, "instruction": str, "unnorm_key": Optional[str]}
            => Returns  {"action": np.ndarray}
        """
        self.model = Alpha1Infer(
            model_name_or_path=model_name_or_path,
            session_length=session_length,
            image_size=image_size,
            down_sample_ratio=down_sample_ratio,
            patch_size=patch_size,
            ctrl_freq=ctrl_freq,
            dynamic_image_size=dynamic_image_size,
            verbose=verbose,
            action_mode=action_mode,
            strict_load=strict_load,
        )

    def predict_action(self, payload: Dict[str, Any]) -> str:
        try:
            response = self.model.predict_action(payload)
            return JSONResponse(response.tolist())
        except Exception as e:  # noqa: E722
            logger.error(traceback.format_exc())
            logger.warning(str(e))
            return "error"

    def run(self, host: str = "0.0.0.0", port: int = 8000) -> None:
        self.app = FastAPI()
        self.app.post("/act")(self.predict_action)
        uvicorn.run(self.app, host=host, port=port)


@dataclass
class DeployConfig:
    # fmt: off
    model_name_or_path: Union[str, Path] = " "                 # HF Hub Path (or path to local run directory)
    # Server Configuration
    host: str = "127.0.0.1"             # Host IP Address
    port: int = 38887                   # Host Port
    # Alpha1Infer / Alpha1Server Configuration
    session_length: int = 4096
    image_size: int=448                 # Image size for input patches
    patch_size: int=14                  # Mini patch size
    downsample_ratio: float=0.5         # Downsample ratio for VLM mlp layer and pixel shuffle
    ctrl_freq: int = 30
    dynamic_image_size: bool = False
    verbose: bool = False
    action_mode: str = None
    strict_load: bool = True
    debug_input_path: Union[str, Path] = " "
    debug_gt_path: Union[str, Path] = " "
    debug: bool=True                   # Debug mode



def _resize_to_chw_uint8(image_like: Any, size: int) -> np.ndarray:
    """Convert any image-like input to resized CHW uint8 array."""
    pil_img = Image.fromarray(np.array(image_like)).resize((size, size), Image.BILINEAR)
    return np.array(pil_img).transpose(2, 0, 1)


def _build_debug_payload(raw_targets: Dict[str, Any], image_size: int) -> Dict[str, Any]:
    """Build a stable payload for local debug inference."""
    return {
        "cam_tensor_head_top": _resize_to_chw_uint8(raw_targets["cam_tensor_head_top"], image_size),
        "cam_tensor_wrist_right": _resize_to_chw_uint8(raw_targets["cam_tensor_wrist_right"], image_size),
        "cam_tensor_wrist_left": _resize_to_chw_uint8(raw_targets["cam_tensor_wrist_left"], image_size),
        "fast_cam_tensor_head_top": _resize_to_chw_uint8(raw_targets["fast_cam_tensor_head_top"], image_size), #fast is 10 frames ahead of slow in the example data
        # Keep fast stream aligned with fast camera source.
        "fast_cam_tensor_wrist_right": _resize_to_chw_uint8(raw_targets["fast+cam_tensor_wrist_right"], image_size),
        "fast_cam_tensor_wrist_left": _resize_to_chw_uint8(raw_targets["fast_cam_tensor_wrist_left"], image_size),
        "depth_values": None,
        "state": torch.zeros((1, 14)),
        "fast_state": torch.zeros((1, 14)),
        "tactile_value": torch.tensor(raw_targets["tactile_value"]),
        "instruction": {"conversation_type": 0, "job_description": "do something random"},
        "gt_actions": torch.randn((1, 14)),
    }


def _decode_json_response_to_action(response: JSONResponse) -> np.ndarray:
    """Decode FastAPI JSONResponse body into action ndarray."""
    action_list = json.loads(response.body.decode("utf-8"))
    return np.array(action_list).reshape(-1, 14)


@draccus.wrap()
def deploy(cfg: DeployConfig) -> None:
    if cfg.debug:
        debug_pickle = cfg.debug_input_path
        gt_pickle = cfg.debug_gt_path
        server = Alpha1Server(
            model_name_or_path=cfg.model_name_or_path,
            session_length=cfg.session_length,
            image_size=cfg.image_size,
            down_sample_ratio=cfg.downsample_ratio,
            patch_size=cfg.patch_size,
            ctrl_freq=cfg.ctrl_freq,
            dynamic_image_size=cfg.dynamic_image_size,
            verbose=cfg.verbose,
            action_mode=cfg.action_mode,
            strict_load=cfg.strict_load,
        )
        raw_targets_list = torch.load(debug_pickle,weights_only=False, map_location = 'cpu')
        gt_action_list = torch.load(gt_pickle,weights_only=False, map_location = 'cpu')
        mse_list = []
        norm_list = []
        image_size = int(cfg.image_size)
        for i in range(len(gt_action_list)):
            raw_targets = raw_targets_list[i]
            gt_action = np.asarray(gt_action_list[i]).reshape(-1, 14)
            payload = _build_debug_payload(raw_targets, image_size=image_size)
            actions = server.predict_action(payload)
            if not isinstance(actions, JSONResponse):
                logger.warning(f"index={i} inference failed: {actions}")
                continue
            actions = _decode_json_response_to_action(actions)
            diff = gt_action - actions
            norm_v = np.linalg.norm(diff)
            mse_v = np.mean(diff ** 2)
            
            print(f'[index: {i}], action mse: {mse_v}')
            mse_list.append(mse_v)
            norm_list.append(norm_v)
        if mse_list:
            print(f"[total metrics (norm_mean, mse_mean)]: {(np.array(norm_list).mean(), np.array(mse_list).mean())}")
        else:
            print("No valid debug samples were processed.")
        


def main() -> None:
    # All hyperparameters are centralized here, then passed into `deploy(cfg)`.
    
    cfg = DeployConfig(
        model_name_or_path=os.path.join(os.getcwd(), "checkpoints/stamp/checkpoint-5000"),
        host="127.0.0.1",
        port=38887,
        session_length=4096,
        image_size=448,
        patch_size=14,
        downsample_ratio=0.5,
        ctrl_freq=30,
        dynamic_image_size=False,
        verbose=False,
        action_mode=None,
        strict_load=True,
        debug_input_path=os.path.join(os.getcwd(), "test_example/stamp/input.pt"),
        debug_gt_path=os.path.join(os.getcwd(), "test_example/stamp/gt.pt"),
        debug=True,
    )
    
    deploy(cfg)


if __name__ == "__main__":
    main()
