# StatefulDataLoader Design Documentation

## High-Level Design

The `StatefulDataLoader` extends PyTorch's `DataLoader` to enable checkpoint resumption without data duplication or skipping. It tracks the exact position in the dataset and preserves the shuffle order across training interruptions.

### Core Concept

```
Normal DataLoader:              StatefulDataLoader:
┌─────────────────┐            ┌─────────────────┐
│ for batch in dl:│            │ for batch in dl:│
│   train(batch)  │            │   train(batch)  │
│                 │            │   if checkpoint:│
│ [Crash!]        │            │     save state  │
│                 │            │                 │
│ Resume from     │            │ Resume from     │
│ beginning ❌    │            │ exact position ✅│
└─────────────────┘            └─────────────────┘
```

### Key Design Decisions

**1. Inheritance vs. Wrapper**
- **Chosen**: Inherit from `DataLoader`
- **Why**: Maintains compatibility with existing code, gets all parent functionality
- **Trade-off**: Couples to PyTorch's DataLoader implementation

**2. State Tracked**
- `epoch`: Current epoch number (used in shuffle seed)
- `current_index`: Position in shuffled indices (sample-level, not batch-level)
- `indices`: Full shuffled order for current epoch
- `generator_state`: Random generator state for reproducibility

**3. Override `__iter__()` Method**
- **Why**: Controls iteration from Python's `for` loop entry point
- **Benefit**: Transparent to training code, no API changes needed
- **Implementation**: Slice indices from `current_index` to skip processed samples

---

## Example Walkthrough

### Scenario: Training Interrupted at Step 2

**Setup:**
```python
dataset = [sample_0, sample_1, ..., sample_19]  # 20 samples
batch_size = 4
shuffle = True
seed = 42
```

### **Epoch 0 - First Run**

```python
# Initialize dataloader
dataloader = StatefulDataLoader(dataset, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(42))

# Start iteration: for batch in dataloader:
# This calls __iter__()
```

**Step 1: `__iter__()` called**
```python
def __iter__(self):
    if self.indices is None:  # True on first call
        self._initialize_epoch()
        # Creates: self.indices = [19, 5, 14, 4, 9, 13, 15, 18, 6, 12, 17, 10, 1, 11, 2, 16, 7, 8, 0, 3]
        # Using: rng = random.Random(42 + 0)  # seed + epoch
```

**Step 2: Yield batches**
```python
    remaining_indices = self.indices[0:]  # All samples
    # remaining_indices = [19, 5, 14, 4, 9, 13, 15, 18, 6, 12, 17, 10, 1, 11, 2, 16, 7, 8, 0, 3]

    # Batch 1: indices [19, 5, 14, 4] → samples [sample_19, sample_5, sample_14, sample_4]
    # current_index = 0 + 4 = 4
    yield batch1

    # Batch 2: indices [9, 13, 15, 18] → samples [sample_9, sample_13, sample_15, sample_18]
    # current_index = 4 + 4 = 8
    yield batch2
```

**Step 3: Checkpoint saved (after batch 2)**
```python
state = dataloader.state_dict()
# Returns:
# {
#   'epoch': 0,
#   'current_index': 8,
#   'indices': [19, 5, 14, 4, 9, 13, 15, 18, 6, 12, 17, 10, 1, 11, 2, 16, 7, 8, 0, 3],
#   'generator_state': <torch.Generator state>,
#   'samples_consumed': 8
# }

torch.save(state, 'checkpoint/dataloader_state.pt')
# [Training crashes here]
```

### **Resume Training**

```python
# Create new dataloader
dataloader = StatefulDataLoader(dataset, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(42))

# Load saved state
state = torch.load('checkpoint/dataloader_state.pt')
dataloader.load_state_dict(state)
# Now: current_index=8, indices=[19, 5, 14, 4, 9, 13, 15, 18, 6, 12, ...]
```

**Resume iteration: `__iter__()` called again**
```python
def __iter__(self):
    if self.indices is None:  # False! (loaded from checkpoint)
        self._initialize_epoch()  # SKIPPED

    remaining_indices = self.indices[8:]  # Start from position 8!
    # remaining_indices = [6, 12, 17, 10, 1, 11, 2, 16, 7, 8, 0, 3]

    # Batch 3: indices [6, 12, 17, 10] → continues exactly where we left off
    # current_index = 8 + 4 = 12
    yield batch3

    # Batch 4: indices [1, 11, 2, 16]
    # current_index = 12 + 4 = 16
    yield batch4

    # ... continues to batch 5
```

**Result:**
- First run processed: `[19, 5, 14, 4, 9, 13, 15, 18]` (8 samples)
- Resume processed: `[6, 12, 17, 10, 1, 11, 2, 16, 7, 8, 0, 3]` (12 samples)
- Combined: All 20 samples, no duplicates, no gaps ✓

---

## Integration Points in train.py

**1. Instantiation** (line 351)
```python
dataloader = StatefulDataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn, generator=g)
```

**2. Load state on resume** (lines 425-429)
```python
dataloader_state_path = os.path.join(resume_from_checkpoint, "dataloader_state.pt")
if os.path.exists(dataloader_state_path):
    dataloader.load_state_dict(torch.load(dataloader_state_path))
```

**3. Save state in checkpoint** (lines 490-491)
```python
torch.save(dataloader.state_dict(), os.path.join(checkpoint_path, "dataloader_state.pt"))
```

**4. Reset for next epoch** (line 514)
```python
dataloader.reset_epoch()  # Increments epoch, resets position, clears indices
```

---

## Testing Instructions

### Run Unit Tests
```bash
# Setup environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run tests
python test_stateful_dataloader.py

# Expected output: "✓ ALL TESTS PASSED!" (9/9 tests)
```

### Key Tests
- **Test 3**: Verifies no data duplication on resume
- **Test 4**: Confirms different shuffle each epoch
- **Test 5**: Validates cross-epoch resume
- **Test 6**: Checks gradient accumulation compatibility

### Manual Verification (Optional)
```python
from train import StatefulDataLoader
from torch.utils.data import Dataset
import torch

class SimpleDataset(Dataset):
    def __len__(self): return 20
    def __getitem__(self, idx): return {'id': idx}

# Train for 2 batches
dl = StatefulDataLoader(SimpleDataset(), batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(42))
batches_run1 = []
for i, batch in enumerate(dl):
    batches_run1.append(batch['id'])
    if i == 1:  # Stop after 2 batches
        state = dl.state_dict()
        break

# Resume
dl2 = StatefulDataLoader(SimpleDataset(), batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(42))
dl2.load_state_dict(state)
batches_run2 = [batch['id'] for batch in dl2]

# Verify
all_ids = batches_run1 + batches_run2
assert len(all_ids) == 20
assert len(set(all_ids)) == 20  # No duplicates
print("✓ Resume successful - no duplicates")
```

---

## Assumptions and Limitations

### Assumptions
1. **Dataset is immutable**: Dataset size/content doesn't change between checkpoints
2. **Deterministic shuffle**: Same seed + epoch → same shuffle order
3. **Single process**: Not designed for distributed data parallel (DDP) training

### Limitations
1. **Memory overhead**: Stores full `indices` array (~40KB for 10K samples)
2. **PyTorch coupling**: Inherits from PyTorch DataLoader, tied to its implementation
3. **No DDP support**: Would need additional coordination for multi-GPU training

### Edge Cases Handled
- ✅ Incomplete last batch (dataset size not divisible by batch_size)
- ✅ Mid-gradient-accumulation checkpoint (aligns with global step)
- ✅ State validation (detects dataset size mismatches)

---

## Performance Characteristics

**Memory**: O(n) where n = dataset size (stores indices array)
**Time**: O(1) per batch (simple array slicing)
**Disk**: ~1KB per checkpoint (state dict is small)

**Compared to alternatives:**
- Re-implementing DataLoader from scratch: More complex, harder to maintain
- Wrapper approach: Extra indirection, less transparent integration
- Skipping samples to resume: Works but wastes compute replaying already-seen data

---

## Future Enhancements

1. **DDP support**: Coordinate state across multiple processes
2. **Compression**: Store indices more efficiently for huge datasets
3. **Validation**: Add checksums to detect dataset changes
4. **Metrics**: Track per-epoch data coverage for debugging
