# Multimodal LLM Training: Stateful DataLoader Implementation

## Overview

`train.py` is a simplified multimodal LLM supervised fine-tuning (SFT) training loop that supports open-source models from Hugging Face. While the training loop saves model checkpoints, optimizer state, and scheduler state, it has a **critical limitation**: the DataLoader state is not saved, making it impossible to resume training from the exact data position.

When training is interrupted and resumed, the DataLoader restarts from the beginning of the epoch, potentially causing:
- **Data duplication**: Seeing the same samples twice
- **Data skipping**: Missing samples that should have been trained on
- **Non-reproducible training**: Different data ordering affects convergence

Your task is to implement a **stateful DataLoader** that can save and restore its iteration state, enabling true resumption from checkpoints.

## Setup

### Environment

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision transformers datasets pillow tensorboard accelerate
```

Or with `uv`:
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch torchvision transformers datasets pillow tensorboard accelerate
```
Or your own solution
### Dataset

Download the training dataset from Hugging Face:

```bash
huggingface-cli download TIGER-Lab/VisualWebInstruct --repo-type dataset --local-dir=./data
```

Update the image path in `train.py` line 56 to match your local directory:
```python
image_paths = [os.path.join("./data/", img) for img in item['image']]
```

## Running Training

Start training on a single GPU:

```bash
python train.py
```

**Note**: The current implementation can only run with `batch_size=2` on 1 H100 GPU without running out of memory.

## Your Task

### Core Requirement: Implement Stateful DataLoader

Implement a DataLoader that:

1. **Saves iteration state** to checkpoint, including:
   - Current position in the dataset
   - Shuffle indices/random state (if shuffling is enabled)
   - Any other state needed to resume from exact position

2. **Restores iteration state** when resuming from checkpoint:
   - Should continue from the exact sample where training was interrupted
   - Should not duplicate or skip any training samples
   - Should maintain the same data ordering as if training never stopped

3. **Supports multimodal and text-only inputs**:
   - Handle variable-length sequences
   - Handle optional image inputs (some samples have images, some don't)
   - Maintain efficient batching and padding

4. **Integrates cleanly into `train.py`**:
   - Minimal changes to existing training loop
   - Clear API for saving/loading state
   - Well-documented code

### Verification

Your implementation should pass this test:
1. Start training and save checkpoint at step 50
2. Stop training
3. Resume from checkpoint
4. Verify that step 51 processes the **next sample** in sequence, not a duplicate or random sample

### Bonus Challenges (Optional)

Improve training efficiency using whatever approaches in the following directions:

1. **Memory Optimization**:
   - Increase maximum batch size from 2 to larger values

2. **Speed Optimization**:
   - reduce total training time for one epoch of data

3. **Generalization**:
   - Design the DataLoader to support other post-training tasks (RLHF, DPO, etc.)
   - Make it extensible for different modalities

**Important**: Optimizations should not significantly degrade training quality or convergence.

## Design Considerations

This DataLoader will eventually be integrated into a production training framework supporting multiple use cases. Consider:

- **Generalization**: Can it work for different datasets and tasks?
- **Extensibility**: Easy to add new features without breaking existing code?
- **Performance**: Efficient for large-scale training?
- **Maintainability**: Clear, well-documented, and testable?

## Submission Requirements

Submit a zip file or tarball containing:

1. **Code**:
   - Your implemented stateful DataLoader
   - Modified `train.py` with integration
   - Any additional utility files or modules
   - A simple test script demonstrating resume functionality

2. **Documentation** (~1-2 pages):
   - High-level design explanation
   - Key implementation decisions and trade-offs
   - Instructions for testing the stateful resume
   - (If applicable) Description of optimizations and their impact
   - Any assumptions or limitations

3. **Reproducibility**:
   - Your submission must be runnable in a standard environment
   - Include a `requirements.txt` or similar
   - Provide clear instructions for setup and testing

## Questions?

If you have questions about the requirements or need clarification, please reach out to [your contact information].

Good luck!
