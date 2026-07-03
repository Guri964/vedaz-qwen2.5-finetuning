import unsloth
import torch

from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

MAX_SEQ_LENGTH = 2048


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-3B-Instruct",
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
)


model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

# ------------------------
# Load Dataset
# ------------------------

train_dataset = load_dataset(
    "json",
    data_files="dataset/train.jsonl",
    split="train",
)

val_dataset = load_dataset(
    "json",
    data_files="dataset/validation.jsonl",
    split="train",
)

# ------------------------
# Chat Template
# ------------------------

def formatting(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
    }

train_dataset = train_dataset.map(formatting)
val_dataset = val_dataset.map(formatting)

# ------------------------
# Trainer
# ------------------------

training_args = SFTConfig(
    output_dir="outputs/qwen2.5-3b-vedaz-lora",

    max_seq_length=2048,

    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,

    learning_rate=2e-4,

    num_train_epochs=5,

    warmup_ratio=0.1,

    logging_steps=1,

    eval_strategy="epoch",

    save_strategy="epoch",

    optim="adamw_8bit",

    lr_scheduler_type="cosine",

    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),

    report_to="none",

    packing=False,

    seed=42,
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,

    train_dataset=train_dataset,
    eval_dataset=val_dataset,

    dataset_text_field="text",

    args=training_args,
)

trainer.train()


SAVE_DIR = "outputs/qwen2.5-3b-vedaz-lora"

model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)


MERGED_DIR = "models/qwen2.5-3b-vedaz-merged"

model.save_pretrained_merged(
    MERGED_DIR,
    tokenizer,
    save_method="merged_16bit",
)

print("=" * 60)
print("Training Completed Successfully!")
print("=" * 60)