# Databricks Dolly 15k LoRA Fine-Tuning

Fine-tune LLaMA/Mistral models using LoRA (Low-Rank Adaptation) on the Databricks Dolly 15k instruction dataset. Optimized for Google Colab with 4-bit quantization and Unsloth acceleration.

## Features

- **4-bit Quantization**: Efficient training with bitsandbytes (bnb-4bit)
- **LoRA PEFT**: Parameter-Efficient Fine-Tuning (only 1-10% parameters updated)
- **Unsloth Optimization**: 2x faster training and inference
- **Multiple Model Support**: LLaMA 3.2, Mistral 7B, Qwen 2.5
- **Export Options**: HuggingFace Hub, GGUF (llama.cpp), Ollama
- **Gradient Checkpointing**: Memory-efficient training
- **ROUGE Evaluation**: Automatic model quality assessment

## Installation

pip install unsloth transformers datasets trl peft bitsandbytes accelerate wandb

## Dataset

### Databricks Dolly 15k

Open-source instruction-following dataset with behavioral categories:
- Brainstorming
- Classification
- Closed QA
- Generation
- Information extraction
- Open QA
- Summarization

### Data Format Conversion

from datasets import load_dataset

dataset = load_dataset("databricks/databricks-dolly-15k", split="train")

def dolly_to_conversation(example):
    conversation = [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]}
    ]
    if example["context"]:
        conversation.insert(0, {"role": "system", "content": example["context"]})
    return {"conversations": conversation}

dataset = dataset.map(dolly_to_conversation)

## Quick Start

### 1. Setup Model

from unsloth import FastLanguageModel
import torch

max_seq_length = 2048
dtype = None  # Auto-detect
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit
)

### 2. Apply LoRA Adapters

from peft import LoraConfig

model = FastLanguageModel.get_peft_model(
    model,
    r=32,                          # LoRA rank
    lora_alpha=64,                 # Scaling factor
    lora_dropout=0.05,             # Dropout rate
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
    use_rslora=False,
    loftq_config=None
)

### 3. Configure Training

from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

args = TrainingArguments(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,  # Effective batch size: 16
    warmup_steps=50,
    num_train_epochs=2,
    learning_rate=2e-4,
    weight_decay=0.0,
    lr_scheduler_type="cosine",
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    logging_steps=10,
    optim="adamw_8bit",
    gradient_checkpointing=True,
    save_total_limit=2,
    output_dir="outputs"
)

### 4. Train Model

from trl import SFTTrainer
from unsloth.chat_templates import train_on_responses_only, get_chat_template

# Setup chat template
tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    dataset_num_proc=2,
    packing=True,
    args=args
)

# Train only on assistant responses
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|start_header_id|>user<|end_header_id|>",
    response_part="<|start_header_id|>assistant<|end_header_id|>"
)

# Start training
print("Starting training...")
trainer_stats = trainer.train()

## LoRA Configuration

| Parameter        | Value                            | Purpose                           |
|------------------|----------------------------------|-----------------------------------|
| r (rank)         | 32                               | LoRA dimensionality reduction     |
| lora_alpha       | 64                               | Scaling factor (usually 2×r)      |
| lora_dropout     | 0.05                             | Prevents overfitting              |
| target_modules   | q_proj, k_proj, v_proj, o_proj   | Attention layers to fine-tune     |

**Memory Savings**: LoRA updates only 1-10% of parameters vs full fine-tuning.

## Training Hyperparameters

| Parameter                    | Value   | Description                        |
|------------------------------|---------|-------------------------------------|
| Batch Size                   | 1       | Per-device training batch          |
| Gradient Accumulation Steps  | 16      | Effective batch size: 16           |
| Learning Rate                | 2e-4    | Optimal for LoRA instruction tuning|
| Epochs                       | 2       | Improves ROUGE-L scores            |
| Warmup Steps                 | 50      | Training stability                 |
| LR Scheduler                 | Cosine  | Smooth learning rate decay         |
| Optimizer                    | AdamW 8-bit | Memory-efficient optimizer      |
| Gradient Checkpointing       | True    | Reduces memory usage               |

## Inference

### Basic Generation

FastLanguageModel.for_inference(model)  # Enable 2x faster inference

messages = [{"role": "user", "content": "Why can camels survive long without water?"}]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt"
).to("cuda")

outputs = model.generate(
    input_ids=inputs,
    max_new_tokens=128,
    use_cache=True,
    temperature=1.5,
    min_p=0.1
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))

### Streaming Generation

from transformers import TextStreamer

text_streamer = TextStreamer(tokenizer, skip_prompt=True)

model.generate(
    input_ids=inputs,
    streamer=text_streamer,
    max_new_tokens=128,
    use_cache=True,
    temperature=1.5,
    min_p=0.1
)

## Model Evaluation (ROUGE Scores)

### Results

| Metric      | LLaMA 3.2 (Failed) | Mistral 7B (Success) |
|-------------|--------------------|-----------------------|
| ROUGE-1     | N/A                | 0.3474                |
| ROUGE-2     | N/A                | 0.1675                |
| ROUGE-L     | 0.18 (Target)      | **0.2714** ✅         |

**Achievement**: Exceeded target ROUGE-L score of 0.215, confirming strong structural coherence.

### Run Evaluation

from datasets import load_metric

rouge = load_metric("rouge")

# Generate predictions
predictions = []
references = []

for example in eval_dataset:
    messages = [{"role": "user", "content": example["instruction"]}]
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, 
                                            add_generation_prompt=True, 
                                            return_tensors="pt").to("cuda")
    
    outputs = model.generate(inputs, max_new_tokens=64)
    pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    predictions.append(pred)
    references.append(example["response"])

# Calculate ROUGE scores
results = rouge.compute(predictions=predictions, references=references)
print(results)

## Saving Models

### Option 1: LoRA Adapters Only (Recommended)

# Local save
model.save_pretrained("lora_model", tokenizer)

# Push to HuggingFace Hub
model.push_to_hub("username/model-name", tokenizer, token="YOUR_HF_TOKEN")

### Option 2: Merged 16-bit Model

model.save_pretrained_merged(
    "merged_model",
    tokenizer,
    save_method="merged_16bit"
)

### Option 3: Merged 4-bit Model

model.save_pretrained_merged(
    "merged_4bit_model",
    tokenizer,
    save_method="merged_4bit"
)

### Option 4: GGUF for llama.cpp

# Q8_0 quantization (high quality)
model.save_pretrained_gguf(
    "gguf_model",
    tokenizer,
    quantization_method="q8_0"
)

# Q4_K_M quantization (recommended, smaller)
model.save_pretrained_gguf(
    "gguf_model",
    tokenizer,
    quantization_method="q4_k_m"
)

# Q5_K_M quantization (balanced)
model.save_pretrained_gguf(
    "gguf_model",
    tokenizer,
    quantization_method="q5_k_m"
)

## GGUF Quantization Methods

| Method   | Description                                  | Use Case                |
|----------|----------------------------------------------|-------------------------|
| q8_0     | 8-bit quantization, highest quality          | Maximum accuracy        |
| q4_k_m   | 4-bit with mixed precision (Q6K/Q4K)         | Recommended default     |
| q5_k_m   | 5-bit with mixed precision (Q6K/Q5K)         | Balanced quality/size   |
| q4_k_s   | 4-bit small, faster inference                | Speed priority          |
| q3_k_m   | 3-bit, very small model size                 | Extreme compression     |

## Loading Saved Models

### Load LoRA Adapters

from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="path/to/lora_model",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True
)

### Load with HuggingFace PEFT

from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model = AutoPeftModelForCausalLM.from_pretrained(
    "path/to/lora_model",
    load_in_4bit=True
)
tokenizer = AutoTokenizer.from_pretrained("path/to/lora_model")

### Load GGUF in llama.cpp

# Download llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make

# Run inference
./main -m path/to/model-unsloth-Q4_K_M.gguf -p "Why can camels survive without water?" -n 128

### Use with Ollama

# Create Modelfile
echo 'FROM ./model-unsloth-Q4_K_M.gguf' > Modelfile

# Create Ollama model
ollama create my-finetuned-model -f Modelfile

# Run inference
ollama run my-finetuned-model "Why can camels survive without water?"

## Chat Templates

### LLaMA 3.1 Format

<|begin_of_text|><|start_header_id|>user<|end_header_id|>
Hello!<|eot_id|><|start_header_id|>assistant<|end_header_id|>
Hey there! How are you?<|eot_id|>

### Mistral Format

[INST] Hello! [/INST] Hey there! How are you?

## Supported Models

- **LLaMA 3.2 1B/3B**: `unsloth/llama-3.2-1b-bnb-4bit`
- **Mistral 7B**: `unsloth/mistral-7b-instruct-v0.3-bnb-4bit`
- **Qwen 2.5**: `unsloth/qwen2.5-7b-bnb-4bit`
- **Phi-3**: `unsloth/phi-3-mini-4k-bnb-4bit`

## Performance Benchmarks

| GPU        | Model Size | Training Time (2 epochs) | VRAM Usage |
|------------|------------|--------------------------|------------|
| T4         | 7B         | ~45-60 min               | 12-14 GB   |
| V100       | 7B         | ~30-40 min               | 14-16 GB   |
| A100       | 7B         | ~20-25 min               | 14-16 GB   |

## Google Colab Integration

### Mount Google Drive

from google.colab import drive
drive.mount('/content/drive')

# Save models to Drive
output_dir = '/content/drive/MyDrive/finetuned_models'
model.save_pretrained(output_dir, tokenizer)

### Enable Weights & Biases Logging

!pip install wandb --upgrade
import wandb

wandb.login()

# Add to TrainingArguments
args = TrainingArguments(
    ...
    report_to="wandb",
    run_name="dolly-15k-finetune"
)

## Troubleshooting

### CUDA Out of Memory
- Reduce `per_device_train_batch_size` to 1
- Increase `gradient_accumulation_steps`
- Enable `gradient_checkpointing=True`
- Use smaller `max_seq_length` (1024 or 512)

### Slow Training
- Ensure `use_cache=True` during training
- Enable `packing=True` for efficient batching
- Use `bf16=True` if supported (A100, H100)

### Poor Quality Outputs
- Increase `num_train_epochs` to 3-5
- Lower `learning_rate` to 1e-4
- Increase LoRA `r` rank to 64
- Add more warmup steps (100-200)

### LoRA Adapters Not Loading
- Ensure `adapter_config.json` exists
- Check HuggingFace token permissions
- Verify model name matches saved path

## Technical Details

### Why LoRA?

LoRA (Low-Rank Adaptation) adds small trainable matrices to frozen pre-trained weights:

