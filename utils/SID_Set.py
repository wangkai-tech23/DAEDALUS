"""SID-Set data loading and multimodal batch construction.

This module provides the shared data interface used by TASK-LVLM adaptation,
DLDP probing, and DAEDALUS training/evaluation. It preserves the original
prompt format and preprocessing path used to produce the released results.
"""

import glob
import hashlib
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor

from model.llava import conversation as conversation_lib
from model.llava.constants import DEFAULT_IMAGE_TOKEN, IGNORE_INDEX
from model.llava.mm_utils import tokenizer_image_token
from model.segment_anything.utils.transforms import ResizeLongestSide
from .utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN


CLASS_NAMES = ("real", "full_synthetic", "tampered")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
SUPPORTED_PERTURBATIONS = {
    "none",
    "jpeg",
    "resize",
    "gaussian_noise",
    "gaussian_blur",
}
MULTIMODAL_TOKEN_OFFSET = 255


def collate_fn(
    batch,
    tokenizer=None,
    conv_type="llava_v1",
    use_mm_start_end=True,
    local_rank=-1,
    cls_token_idx=None,
):
    """Assemble SID-Set samples into the multimodal model input format.

    The public training scripts retain ``local_rank`` and ``cls_token_idx`` in
    the signature for compatibility with the original experiment interface.
    The task-specific ``[CLS]`` hidden representation is later used as the FDR
    in the paper, while its token position is resolved inside the model.
    """
    del local_rank, cls_token_idx  # Kept in the public API for compatibility.

    image_path_list = []
    images_list = []
    images_clip_list = []
    conversation_list = []
    masks_list = []
    label_list = []
    cls_labels_list = []
    resize_list = []
    questions_list = []
    sampled_classes_list = []
    offset_list = [0]
    conversation_count = 0
    inferences = []
    has_text_description = []

    for (
        image_path,
        image,
        image_clip,
        conversations,
        masks,
        label,
        cls_label,
        resize,
        questions,
        sampled_classes,
        inference,
        has_text,
    ) in batch:
        image_path_list.append(image_path)
        images_list.append(image)
        images_clip_list.append(image_clip)
        conversation_list.extend(conversations)
        masks_list.append(masks.float())
        label_list.append(label)
        cls_labels_list.append(torch.tensor(cls_label))
        resize_list.append(resize)
        questions_list.append(questions)
        sampled_classes_list.append(sampled_classes)
        conversation_count += len(conversations)
        offset_list.append(conversation_count)
        inferences.append(inference)
        has_text_description.append(has_text)

    # Expand the image placeholder into the multimodal start/end token format.
    if use_mm_start_end:
        replacement = (
            DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        )
        conversation_list = [
            conversation.replace(DEFAULT_IMAGE_TOKEN, replacement)
            for conversation in conversation_list
        ]

    original_input_ids = [
        tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
        for prompt in conversation_list
    ]
    original_lengths = [len(token_ids) for token_ids in original_input_ids]

    input_ids = torch.nn.utils.rnn.pad_sequence(
        original_input_ids,
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    )
    attention_masks = input_ids.ne(tokenizer.pad_token_id)

    # Language-model targets are enabled only when a textual target is present.
    targets = []
    for index in range(len(conversation_list)):
        if has_text_description[index]:
            target = input_ids[index].clone()
        else:
            target = torch.full_like(input_ids[index], IGNORE_INDEX)
        targets.append(target)
    targets = torch.stack(targets)

    conversation_template = conversation_lib.default_conversation.copy()
    separator = (
        conversation_template.sep + conversation_template.roles[1] + ": "
        if conv_type == "llava_v1"
        else "[/INST] "
    )

    # Mask instruction tokens while preserving the original tokenization check.
    for index, (conversation, target, original_length) in enumerate(
        zip(conversation_list, targets, original_lengths)
    ):
        rounds = conversation.split(conversation_template.sep2)
        current_length = 1
        target[:current_length] = IGNORE_INDEX

        for round_text in rounds:
            if round_text == "":
                break

            parts = round_text.split(separator)
            if len(parts) != 2:
                print(f"Warning: Unexpected conversation format at index {index}")
                continue

            parts[0] += separator
            if DEFAULT_IMAGE_TOKEN in conversation:
                round_length = len(tokenizer_image_token(round_text, tokenizer))
                instruction_length = (
                    len(tokenizer_image_token(parts[0], tokenizer)) - 2
                )
            else:
                round_length = len(tokenizer(round_text).input_ids)
                instruction_length = len(tokenizer(parts[0]).input_ids) - 2

            target[
                current_length : current_length + instruction_length
            ] = IGNORE_INDEX
            current_length += round_length

        if current_length != original_length:
            print(f"Length mismatch in conversation {index}:")
            print(
                f"current_length={current_length}, "
                f"original_length={original_length}"
            )
            print(f"conversation={conversation}")

        assert current_length == original_length, (
            "Conversation tokenization mismatch: "
            f"current_length={current_length}, original_length={original_length}"
        )
        target[current_length:] = IGNORE_INDEX

    if not inferences[0]:
        truncate_length = tokenizer.model_max_length - MULTIMODAL_TOKEN_OFFSET
        if input_ids.shape[1] > truncate_length:
            input_ids = input_ids[:, :truncate_length]
            targets = targets[:, :truncate_length]
            attention_masks = attention_masks[:, :truncate_length]

    return {
        "image_paths": image_path_list,
        "images": torch.stack(images_list, dim=0),
        "images_clip": torch.stack(images_clip_list, dim=0),
        "input_ids": input_ids,
        "cls_labels": torch.stack(cls_labels_list).view(-1),
        "labels": targets,
        "attention_masks": attention_masks,
        "masks_list": masks_list,
        "cls_labels_list": cls_labels_list,
        "label_list": label_list,
        "resize_list": resize_list,
        "offset": torch.LongTensor(offset_list),
        "questions_list": questions_list,
        "sampled_classes_list": sampled_classes_list,
        "inference": inferences[0],
        "conversation_list": conversation_list,
    }


class CustomDataset(torch.utils.data.Dataset):
    """SID-Set dataset for three-class image authenticity classification.

    Labels are fixed as ``0=real``, ``1=fully synthetic``, and ``2=tampered``.
    The loader returns both CLIP-preprocessed inputs and the auxiliary image
    representation expected by the existing TASK-LVLM checkpoint interface.
    """

    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    img_size = 1024
    ignore_label = 255

    def __init__(
        self,
        base_image_dir,
        tokenizer,
        vision_tower,
        split="train",
        precision: str = "fp32",
        image_size: int = 224,
        perturbation: str = "none",
        perturbation_value: float = 0.0,
        perturbation_seed: int = 2026,
    ):
        self.base_image_dir = base_image_dir
        self.image_size = image_size
        self.tokenizer = tokenizer
        self.precision = precision
        self.split = split
        self.perturbation = str(perturbation).lower()
        self.perturbation_value = float(perturbation_value)
        self.perturbation_seed = int(perturbation_seed)

        if self.perturbation not in SUPPORTED_PERTURBATIONS:
            raise ValueError(
                f"Unsupported perturbation: {self.perturbation}. "
                f"Expected one of {sorted(SUPPORTED_PERTURBATIONS)}"
            )
        if self.split != "validation" and self.perturbation != "none":
            raise ValueError(
                "Robustness perturbations are restricted to the validation "
                "split so that the training distribution remains unchanged."
            )

        print(
            f"[SID-Set] split={self.split}, "
            f"perturbation={self.perturbation}, "
            f"value={self.perturbation_value}, "
            f"seed={self.perturbation_seed}"
        )

        self.transform = ResizeLongestSide(image_size)
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(
            vision_tower
        )

        split_dir = os.path.join(base_image_dir, split)
        for directory_name in CLASS_NAMES:
            directory_path = os.path.join(split_dir, directory_name)
            if not os.path.isdir(directory_path):
                raise ValueError(
                    f"Required SID-Set directory does not exist: "
                    f"{directory_path}"
                )

        self.images = []
        self.cls_labels = []

        # Preserve the original enumeration behavior used by the experiments.
        real_images = glob.glob(os.path.join(split_dir, "real", "*.jpg"))
        full_synthetic_images = glob.glob(
            os.path.join(split_dir, "full_synthetic", "*.png")
        )
        tampered_images = glob.glob(
            os.path.join(split_dir, "tampered", "*.png")
        )

        valid_tampered_images = []
        for image_path in tampered_images:
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            mask_path = os.path.join(
                split_dir,
                "masks",
                f"{base_name}_mask.png",
            )
            if os.path.exists(mask_path):
                valid_tampered_images.append(image_path)
            else:
                print(f"Mask not found for: {image_path}")

        self.images.extend(real_images)
        self.images.extend(full_synthetic_images)
        self.images.extend(valid_tampered_images)

        self.cls_labels.extend(
            [CLASS_TO_INDEX["real"]] * len(real_images)
        )
        self.cls_labels.extend(
            [CLASS_TO_INDEX["full_synthetic"]]
            * len(full_synthetic_images)
        )
        self.cls_labels.extend(
            [CLASS_TO_INDEX["tampered"]] * len(valid_tampered_images)
        )

        print(f"\nSID-Set statistics for the {split} split:")
        print(f"Real images: {len(real_images)}")
        print(f"Fully synthetic images: {len(full_synthetic_images)}")
        print(
            "Tampered images: "
            f"{len(valid_tampered_images)} valid / "
            f"{len(tampered_images)} total"
        )

    def __len__(self):
        return len(self.images)

    def preprocess(self, image: torch.Tensor) -> torch.Tensor:
        """Normalize pixel values and pad the image to a square input."""
        image = (image - self.pixel_mean) / self.pixel_std
        height, width = image.shape[-2:]
        pad_height = self.img_size - height
        pad_width = self.img_size - width
        return F.pad(image, (0, pad_width, 0, pad_height))

    def _generate_response(self, cls_label, image_name):
        """Return the fixed task response used by the released checkpoint."""
        del image_name  # Retained in the signature for compatibility.
        if cls_label == CLASS_TO_INDEX["real"]:
            return "[CLS] The image is real"
        if cls_label == CLASS_TO_INDEX["full_synthetic"]:
            return "[CLS] The image is full synthetic"
        return "[CLS] The image is tampered [SEG]"

    def _apply_perturbation(
        self,
        image: np.ndarray,
        image_path: str,
    ) -> np.ndarray:
        """Apply a deterministic post-processing perturbation before preprocessing.

        ``gaussian_noise`` uses a standard deviation in the 0--255 pixel
        domain. The per-image seed is derived from the file path to keep the
        robustness evaluation reproducible across runs.
        """
        if self.perturbation == "none":
            return image

        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Invalid RGB image for perturbation: {image_path}")

        value = self.perturbation_value

        if self.perturbation == "jpeg":
            quality = int(round(value))
            if not 1 <= quality <= 100:
                raise ValueError(
                    f"JPEG quality must be in [1, 100], got {quality}"
                )
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            success, encoded = cv2.imencode(
                ".jpg",
                image_bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), quality],
            )
            if not success:
                raise RuntimeError(f"JPEG encoding failed for {image_path}")
            decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded_bgr is None:
                raise RuntimeError(f"JPEG decoding failed for {image_path}")
            return cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)

        if self.perturbation == "resize":
            scale = float(value)
            if not 0.0 < scale <= 1.0:
                raise ValueError(
                    f"Resize scale must be in (0, 1], got {scale}"
                )
            height, width = image.shape[:2]
            resized_width = max(1, int(round(width * scale)))
            resized_height = max(1, int(round(height * scale)))
            small = cv2.resize(
                image,
                (resized_width, resized_height),
                interpolation=cv2.INTER_AREA,
            )
            return cv2.resize(
                small,
                (width, height),
                interpolation=cv2.INTER_CUBIC,
            )

        if self.perturbation == "gaussian_noise":
            sigma = float(value)
            if sigma < 0:
                raise ValueError(
                    f"Gaussian-noise sigma must be >= 0, got {sigma}"
                )
            path_hash = int(
                hashlib.md5(image_path.encode("utf-8")).hexdigest()[:8],
                16,
            )
            seed = (self.perturbation_seed + path_hash) % (2**32)
            random_generator = np.random.default_rng(seed)
            noise = random_generator.normal(
                0.0,
                sigma,
                size=image.shape,
            ).astype(np.float32)
            noisy_image = np.clip(
                image.astype(np.float32) + noise,
                0.0,
                255.0,
            )
            return noisy_image.astype(np.uint8)

        if self.perturbation == "gaussian_blur":
            sigma = float(value)
            if sigma <= 0:
                raise ValueError(
                    f"Gaussian-blur sigma must be > 0, got {sigma}"
                )
            kernel_size = max(3, int(2 * np.ceil(3 * sigma) + 1))
            if kernel_size % 2 == 0:
                kernel_size += 1
            return cv2.GaussianBlur(
                image,
                (kernel_size, kernel_size),
                sigmaX=sigma,
                sigmaY=sigma,
                borderType=cv2.BORDER_REFLECT_101,
            )

        raise RuntimeError(f"Unhandled perturbation: {self.perturbation}")

    def __getitem__(self, index):
        image_path = self.images[index]
        image_name = os.path.basename(image_path)
        cls_label = self.cls_labels[index]

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Perturb the raw RGB image before every model-specific transform.
        image = self._apply_perturbation(image, image_path)

        image_clip = self.clip_image_processor.preprocess(
            image,
            return_tensors="pt",
        )["pixel_values"][0]

        resized_image = self.transform.apply_image(image)
        resize = resized_image.shape[:2]
        model_image = self.preprocess(
            torch.from_numpy(resized_image)
            .permute(2, 0, 1)
            .contiguous()
        )

        mask_tensor = torch.zeros((1, resize[0], resize[1]))
        if cls_label == CLASS_TO_INDEX["tampered"]:
            base_name = os.path.splitext(image_name)[0]
            mask_path = os.path.join(
                self.base_image_dir,
                self.split,
                "masks",
                f"{base_name}_mask.png",
            )
            if os.path.exists(mask_path):
                mask_image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask_image is None:
                    raise FileNotFoundError(
                        f"Failed to read mask: {mask_path}"
                    )
                mask_image = self.transform.apply_image(mask_image)
                mask_tensor = torch.from_numpy(
                    mask_image / 255.0
                ).unsqueeze(0)

        # Keep the original instruction and response format unchanged.
        conversation = conversation_lib.default_conversation.copy()
        conversation.append_message(
            conversation.roles[0],
            f"{DEFAULT_IMAGE_TOKEN}\n"
            "Can you identify if this image is real, full synthetic, or "
            "tampered image? Please mask the tampered regions if it is "
            "tampered.",
        )
        conversation.append_message(
            conversation.roles[1],
            self._generate_response(cls_label, image_name),
        )
        prompt = conversation.get_prompt()

        language_target = torch.ones(
            mask_tensor.shape[1],
            mask_tensor.shape[2],
        ) * self.ignore_label

        return (
            image_path,
            model_image,
            image_clip,
            [prompt],
            mask_tensor,
            language_target,
            cls_label,
            resize,
            None,
            None,
            False,
            None,
        )
