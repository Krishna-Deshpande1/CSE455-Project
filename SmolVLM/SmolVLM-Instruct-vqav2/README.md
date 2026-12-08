---
library_name: peft
license: apache-2.0
base_model: HuggingFaceTB/SmolVLM-Instruct
tags:
- base_model:adapter:HuggingFaceTB/SmolVLM-Instruct
- lora
- transformers
pipeline_tag: text-generation
model-index:
- name: SmolVLM-Instruct-vqav2
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# SmolVLM-Instruct-vqav2

This model is a fine-tuned version of [HuggingFaceTB/SmolVLM-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct) on an unknown dataset.

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 0.0001
- train_batch_size: 4
- eval_batch_size: 8
- seed: 42
- gradient_accumulation_steps: 4
- total_train_batch_size: 16
- optimizer: Use OptimizerNames.PAGED_ADAMW_8BIT with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: linear
- lr_scheduler_warmup_steps: 50
- num_epochs: 1

### Training results



### Framework versions

- PEFT 0.22.0
- Transformers 5.27.0
- Pytorch 2.15.0+cu132
- Datasets 5.2.0
- Tokenizers 0.23.3