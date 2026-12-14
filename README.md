# SCT_GenAI_2 — Parameter-Efficient Fine-Tuning with Unsloth (Colab Free T4)

## Overview
Fine-tuned **Qwen2.5-3B-Instruct (4-bit)** using **Unsloth + QLoRA** on a **Google Colab Tesla T4 GPU (<15 GB VRAM)** for **Customer Support Intent Classification** as part of the SkillCraft Technology Generative AI Internship.

## Workflow
1. Configured Tesla T4 GPU runtime on Google Colab and installed Unsloth (`trl`, `peft`, `bitsandbytes`, `datasets`).
2. Benchmarked Base Model outputs on customer support queries.
3. Prepared a labeled dataset covering 5 support intents (`Billing_Issue`, `Subscription_Management`, `Order_Address_Change`, `Invoice_Request`, `Technical_Bug`).
4. Applied LoRA (`r=16`, `lora_alpha=16`) and trained via `SFTTrainer`, logging and plotting the training loss curve.
5. Evaluated Base vs. Fine-Tuned outputs and exported LoRA adapter weights.

## Deliverables
- **Fine-Tuning Notebook:** `Untitled.ipynb`
- **Training Loss Graph:** `training_loss.png`
- **Side-by-Side Comparison:** `comparison_results.csv`
