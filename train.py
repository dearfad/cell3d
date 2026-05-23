import json
import os
import math
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from peft import LoraConfig, get_peft_model

MODEL_PATH = Path("model/Qwen/Qwen2.5-VL-3B-Instruct")
DATASET_PATH = Path("dataset.json")
LORA_OUTPUT = Path("lora_output")
INSTRUCTION = "请分析这张细胞图像的特征"


class CellDataset(Dataset):
    def __init__(self, records, processor):
        self.records = records
        self.processor = processor

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        image_path = record["image"]
        target = record["target"]

        image = Image.open(image_path).convert("RGB")
        image.thumbnail((384, 384), Image.LANCZOS)

        user_msg = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": INSTRUCTION},
                ],
            },
        ]
        prompt = self.processor.apply_chat_template(
            user_msg, tokenize=False, add_generation_prompt=True
        )

        user_inputs = self.processor(
            text=[prompt],
            images=[image],
            padding=False,
            return_tensors="pt",
        )

        assistant_text = target + self.processor.tokenizer.eos_token
        assistant_ids = self.processor.tokenizer(
            assistant_text, padding=False, return_tensors="pt"
        )["input_ids"][0]

        input_ids = torch.cat([user_inputs["input_ids"][0], assistant_ids])
        labels = torch.cat(
            [torch.full_like(user_inputs["input_ids"][0], -100), assistant_ids]
        )

        return {
            "input_ids": input_ids,
            "labels": labels,
            "pixel_values": user_inputs["pixel_values"],
            "image_grid_thw": user_inputs["image_grid_thw"],
        }


def collate_fn(batch):
    input_ids = [item["input_ids"] for item in batch]
    labels = [item["labels"] for item in batch]
    pixel_values = torch.cat([item["pixel_values"] for item in batch], dim=0)
    image_grid_thw = torch.cat([item["image_grid_thw"] for item in batch], dim=0)

    padded_input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=151643
    )
    padded_labels = torch.nn.utils.rnn.pad_sequence(
        labels, batch_first=True, padding_value=-100
    )
    attention_mask = (padded_input_ids != 151643).long()

    return {
        "input_ids": padded_input_ids,
        "labels": padded_labels,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    print(f"Loaded {len(records)} records")

    processor = Qwen2_5_VLProcessor.from_pretrained(MODEL_PATH)
    processor.tokenizer.padding_side = "right"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",

    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = CellDataset(records, processor)
    train_size = max(1, int(len(dataset) * 0.8))
    train_dataset, eval_dataset = (
        dataset,
        None,
    )

    training_args = TrainingArguments(
        output_dir=str(LORA_OUTPUT),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=25,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        report_to=["tensorboard"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate_fn,
        processing_class=processor.tokenizer,
    )

    trainer.train()
    trainer.save_model(LORA_OUTPUT)
    processor.save_pretrained(LORA_OUTPUT)
    print(f"LoRA weights saved to {LORA_OUTPUT}")


if __name__ == "__main__":
    main()
