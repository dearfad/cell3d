import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor
from peft import PeftModel

MODEL_PATH = Path("model/Qwen/Qwen2.5-VL-3B-Instruct")
LORA_PATH = Path("lora_output")
INSTRUCTION = "请分析这张细胞图像的特征"


def predict(image_path: str) -> str:
    processor = Qwen2_5_VLProcessor.from_pretrained(MODEL_PATH)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",

    )
    model = PeftModel.from_pretrained(model, LORA_PATH)

    image = Image.open(image_path).convert("RGB")
    image.thumbnail((384, 384), Image.LANCZOS)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": INSTRUCTION},
            ],
        },
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[prompt], images=[image], padding=True, return_tensors="pt"
    ).to(model.device)

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        temperature=None,
        top_p=None,
    )
    generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
    output = processor.tokenizer.decode(
        generated_ids[0], skip_special_tokens=True
    )
    return output.strip()


def main():
    if len(sys.argv) < 2:
        print("Usage: uv run python predict.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not Path(image_path).exists():
        print(f"Error: file not found: {image_path}")
        sys.exit(1)

    result = predict(image_path)
    print(result)


if __name__ == "__main__":
    main()
