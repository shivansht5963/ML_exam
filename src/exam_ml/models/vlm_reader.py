"""Single-page Qwen inference for the unquantized baseline."""

from functools import cached_property
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps

from exam_ml.config.schemas import ModelConfig
from exam_ml.data.manifest import sha256_file
from exam_ml.models.base import PageTranscription


class VLMReader:
    def __init__(self, config: ModelConfig, *, device: str = "auto") -> None:
        self.config = config
        self.device = device

    @cached_property
    def _components(self):
        cfg = self.config
        if cfg.family != "qwen3_vl" or cfg.quantization != "none" or cfg.temperature != 0:
            raise ValueError("Select the qwen3_vl_4b_baseline profile for greedy FP16 inference.")
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if self.device not in {"auto", "cuda"} or not torch.cuda.is_available():
            raise RuntimeError(
                "FP16 baseline requires CUDA. Enable a GPU in the notebook settings."
            )

        processor = AutoProcessor.from_pretrained(cfg.hf_model_id, revision=cfg.revision)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            cfg.hf_model_id,
            revision=cfg.revision,
            dtype=torch.float16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        ).eval()
        return processor, model

    def predict_page(self, image_path: Path, *, prompt: str | None = None) -> PageTranscription:
        import torch
        import transformers

        cfg = self.config
        with Image.open(image_path) as source:
            page = ImageOps.exif_transpose(source).convert("RGB")

        processor, model = self._components
        instruction = prompt or cfg.diplomatic_prompt
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": instruction},
                ],
            }
        ]
        template = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[template],
            images=[page],
            return_tensors="pt",
            size={"shortest_edge": 65_536, "longest_edge": cfg.max_image_pixels},
        ).to("cuda:0")
        start = perf_counter()
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=cfg.max_new_tokens)
        new_ids = generated[0, inputs.input_ids.shape[1] :].tolist()
        elapsed_ms = (perf_counter() - start) * 1000
        text = processor.decode(
            new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return PageTranscription(
            sample_id=image_path.stem,
            image_path=str(image_path),
            predicted_text=text,
            model_name=cfg.hf_model_id,
            latency_ms=elapsed_ms,
            metadata={
                "model_revision": model.config._commit_hash,
                "precision": "fp16",
                "gpu": torch.cuda.get_device_name(0),
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
                "prompt": instruction,
                "image_sha256": sha256_file(image_path),
                "max_image_pixels": cfg.max_image_pixels,
                "decoding": "greedy",
                "max_new_tokens": cfg.max_new_tokens,
                "generated_tokens": len(new_ids),
                "reached_token_limit": len(new_ids) >= cfg.max_new_tokens,
            },
        )
