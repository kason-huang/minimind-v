# MiniMind-V - Agent Coding Guidelines

## Project Overview
MiniMind-V is a minimal Vision-Language Model (VLM) implementation that adds vision capabilities to MiniMind LLM. Uses CLIP encoder for image understanding and trains with two-stage pipeline: pretraining (image description) + SFT (dialogue style).

## Build/Train/Eval Commands

### Environment Setup
```bash
pip install -r requirements.txt
git clone https://huggingface.co/openai/clip-vit-base-patch16 ./model/vision_model/
```

### Pretraining (Image Description)
```bash
python trainer/train_pretrain_vlm.py --epochs 4 --from_weight llm --freeze_llm 1
```
Key flags: `--from_weight`, `--freeze_llm`, `--from_resume` (checkpoint resumption), `--use_wandb` (SwanLab logging)

### SFT Training (Dialogue)
```bash
python trainer/train_sft_vlm.py --epochs 2 --from_weight pretrain_vlm
```
Key flags: `--from_weight`, `--from_resume`, `--use_wandb`, `--learning_rate`, `--batch_size`

### Multi-GPU Training
```bash
torchrun --nproc_per_node N trainer/train_sft_vlm.py
```

### Evaluation/Inference
```bash
# PyTorch weights
python eval_vlm.py --load_from model --weight sft_vlm

# Transformers format
python eval_vlm.py --load_from MiniMind2-V
```
Key flags: `--max_new_tokens`, `--temperature`, `--top_p`, `--image_dir`

### Web UI
```bash
python scripts/web_demo_vlm.py
```
Launches Gradio interface at http://0.0.0.0:8888

### Model Conversion
```bash
python scripts/convert_vlm.py
```
Converts PyTorch .pth to Transformers format

### Running Single Test
**No test files exist** - Use `eval_vlm.py` with specific `--image_dir` path for targeted testing.

## Code Style Guidelines

### Import Organization
```python
import os
import sys

# Module path setup (trainer/dataset only)
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Standard library
import argparse, time, warnings

# Third-party (grouped by library)
import torch
from torch import nn, optim
from transformers import AutoTokenizer
from typing import Optional, Tuple, List

# Local imports last
from model.model_vlm import MiniMindVLM, VLMConfig
from dataset.lm_dataset import VLMDataset

warnings.filterwarnings('ignore')
```

### Naming Conventions
- **Functions/Variables**: `snake_case` (`train_epoch`, `input_ids`, `hidden_size`)
- **Classes**: `PascalCase` (`MiniMindVLM`, `VLMConfig`, `VLMDataset`)
- **Private/Internal**: `_snake_case` prefix (`_norm`, `_orig_mod`)
- **Configuration**: Use objects not globals: `VLMConfig(hidden_size=512)`

### Type Hints
- **Model classes**: Extensive type hints required
  ```python
  def forward(self, input_ids: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            pixel_values: Optional[torch.FloatTensor] = None) -> CausalLMOutputWithPast:
  ```
- **Training scripts**: Minimal type hints acceptable
- **Dataset**: Type hints on `__getitem__` only

### Formatting
- **Indentation**: 4 spaces (Python standard)
- **Line length**: ~100 characters (some longer lines acceptable)
- **Quotes**: Single quotes for strings (`'string'`), double in f-strings with Chinese
- **Spacing**: Spaces around operators, no spaces in parens
- **Strings**: f-strings preferred: `f'{variable}'`

### Documentation
- **NO docstrings** - Use inline comments instead
- **Comments**: Chinese language preferred
- **Section separators**: Unicode dividers:
  ```python
  # ========== 1. Section Title ==========
  ```
- **Inline comments**: `statement  # comment in Chinese`

### Error Handling
- Minimal explicit try-except
- Rely on PyTorch exceptions
- Defensive checks: `if condition: return None`
- Warning suppression: `warnings.filterwarnings('ignore')`

## Architecture Patterns

### Model Structure
- **VLM inherits LLM**: `class MiniMindVLM(MiniMindForCausalLM)`
- **Vision encoder frozen**: CLIP model, never saves vision_encoder weights
- **Projection layer**: Simple linear mapping: 768 → hidden_size
- **Image tokens**: 196 CLIP tokens replaced by `@`*196 special tokens

### Training Pipeline
1. **Pretrain**: Freeze LLM, train only `vision_proj` + last LLM layer
2. **SFT**: Train `vision_proj` + full LLM
3. **Checkpointing**: Saves `out/*.pth` (weights) + `checkpoints/*_resume.pth` (state)

### Data Format
- **Parquet format**: `pretrain_data.parquet`, `sft_data.parquet`
- **Schema**: `{"conversations": [...], "image_bytes": b"..."}`
- **Image token**: `<image>` placeholder in conversation text

## Model Variants
| Variant | Params | Hidden | Layers | Config |
|---------|---------|---------|---------|--------|
| Small | 26M | 512 | 8 | `--hidden_size 512 --num_hidden_layers 8` |
| Base | 104M | 768 | 16 | `--hidden_size 768 --num_hidden_layers 16` |
| MoE | 26M/104M | - | - | `--use_moe 1` |

## Important Constraints
- **NEVER save vision_encoder**: Frozen CLIP, excluded from checkpoints
- **Use checkpoint resumption**: `--from_resume 1` handles GPU count changes
- **Mixed precision**: bfloat16 default for training
- **Logging**: SwanLab (not WandB) for domestic network compatibility
- **No tests**: Use `eval_vlm.py` with custom `--image_dir` for validation

## Common Patterns

### Parameter Initialization
```python
vlm_config = VLMConfig(hidden_size=512, num_hidden_layers=8, use_moe=False)
model, tokenizer, preprocess = init_vlm_model(vlm_config, from_weight='llm')
```

### Gradient Accumulation
```python
loss = loss / args.accumulation_steps
scaler.scale(loss).backward()

if (step + 1) % args.accumulation_steps == 0:
    scaler.step(optimizer)
    optimizer.zero_grad(set_to_none=True)
```

### Distributed Training
```python
if is_main_process():
    Logger(message)  # Only rank 0 logs
```

### Atomic Checkpoint Saving
```python
ckp_tmp = ckp_path + '.tmp'
torch.save(clean_state_dict, ckp_tmp)
os.replace(ckp_tmp, ckp_path)  # Atomic, prevents corruption
```

## File Locations
- **Models**: `model/model_vlm.py`, `model/model_minimind.py`
- **Training**: `trainer/train_pretrain_vlm.py`, `trainer/train_sft_vlm.py`
- **Utils**: `trainer/trainer_utils.py`
- **Dataset**: `dataset/lm_dataset.py`
- **Eval**: `eval_vlm.py`
- **Scripts**: `scripts/web_demo_vlm.py`, `scripts/convert_vlm.py`
- **Weights**: `out/*.pth` (model), `checkpoints/*_resume.pth` (training state)
- **Data**: `dataset/*.parquet`

## Device Handling
- Default: `cuda` if available else `cpu`
- Multi-GPU: Use `torchrun --nproc_per_node N`
- Manual device: `--device cuda:0` or `cuda:1`
