# Guidance — Unsloth as a fine-tuning path for Overbook (Khalifa ML)

Source: Instagram reel https://www.instagram.com/reel/DgXjh68IsAK/ by **@baniascodes** (2026-11-30), "How to train your own AI model with Unsloth".
Captured by Commander 2026-11-30. This is guidance for the Overbook / Khalifa ML classification project — a candidate to evaluate, not a decision to switch.

## What the reel says
- **Unsloth** is a library that fine-tunes LLMs **2–5× faster with far less VRAM** than standard Hugging Face training, via hand-written Triton kernels and 4-bit/16-bit LoRA.
- Workflow shown: pick a base model → load with `FastLanguageModel.from_pretrained(..., load_in_4bit=True)` → attach LoRA adapters (`get_peft_model`) → train with `SFTTrainer` → save/export (GGUF / merged 16-bit) → run locally (Ollama / vLLM).
- It is built for **GPU** fine-tuning; the free path the creator implies is a Colab/Kaggle GPU notebook.

## Hard reality on this machine (checked 2026-11-30)
- No `nvidia-smi` on PATH; `torch 2.14.1+cpu`; `torch.cuda.is_available()` = **False**. This is a **CPU-only** box right now.
- Therefore Unsloth **cannot train here as-is**. Any Unsloth run must happen on a GPU: a rented GPU (Colab / Kaggle free tier / RunPod / Vast), or the planned Orca compute-node laptop if it has a CUDA GPU.

## Does Unsloth even fit a tabular tabular classifier?
Overbook predicts `IsCanceled` from 32 structured booking columns (~79k rows). That is classic **tabular binary classification**, where gradient-boosted trees (XGBoost / LightGBM / CatBoost) usually beat LLMs and are far cheaper. Unsloth is an **LLM fine-tuning** tool, so it only makes sense here if we deliberately reframe the task.

Two honest ways to use it for Overbook:
1. **Synthetic-tabular LLM (research branch only):** serialize each booking row to a short text record ("hotel=City, lead_time=…, is_canceled=?") and LoRA-fine-tune a small instruct model (e.g. Qwen2.5-1.5B / Llama-3.2-1B under 4-bit on a GPU) to emit the label. Compare its ROC-AUC / PR-AUC / Brier on the same holdout against the tree baseline. Treat it as an *experiment*, never the production model unless it wins and is cheaper to run.
2. **Data-augmentation / explanation helper:** use a small fine-tuned model to generate plain-language explanations of why a booking is high-risk, on top of the tree model's SHAP values. This does not replace the classifier.

## If we pursue it — guardrails (unchanged project rules)
- Same leakage firewall: prediction point is "Book Now" click; drop `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, post-booking modification/reminder fields, PII, row ids.
- Same 20% holdout; `--confirm-final` before any final evaluation; no metric fabrication.
- Pointer-only data: reference `F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv`; never copy it into the repo.
- GPU-only dependency: document `unsloth`, `trl`, `peft`, `bitsandbytes`, `transformers`, CUDA version pins in a **separate** `classification/experiments/unsloth/requirements-gpu.txt`; do not pollute the CPU `requirements.txt`.
- No commits/pushes unless asked.

## Suggested next steps (when the human wants it)
1. Confirm a GPU target (Colab/Kaggle notebook first; free tier is enough for a 1–2B model on a 79k-row synthetic set).
2. Build a tiny text-serialization + LoRA script under `classification/experiments/unsloth/`, `--smoke` on a 1k-row sample.
3. Run the same holdout used by `experiments/holdout_audit.py`; compare against the top tree config.
4. Decision rule: adopt only if it beats the tree baseline on ROC-AUC/PR-AUC or is materially better on Brier/calibration at acceptable inference cost — otherwise record it as a documented negative result.

## Bottom line
Unsloth is a legitimate, fast LLM fine-tuner, but on this CPU-only machine it is a **research branch that requires a GPU**, not a drop-in for the tabular classifier. Keep the tree pipeline as the baseline; test Unsloth-framed variants on a GPU only if the human wants that experiment.
