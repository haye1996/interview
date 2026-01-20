"""
Unit tests for StatefulDataLoader

These tests verify that the StatefulDataLoader correctly:
1. Tracks iteration state (position, shuffle order)
2. Saves and restores state from checkpoints
3. Resumes training without data duplication or skipping
4. Handles epoch boundaries correctly
5. Works with gradient accumulation patterns

Run with: python test_stateful_dataloader.py
"""

import torch
from torch.utils.data import Dataset
import random


class DummyDataset(Dataset):
    """Simple dataset for testing - returns sample index as data"""
    def __init__(self, size=100):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return {'id': idx, 'data': f"sample_{idx}"}


def simple_collate_fn(batch):
    """Simple collate function for testing"""
    ids = [item['id'] for item in batch]
    return {'ids': torch.tensor(ids), 'batch_size': len(batch)}


# Import StatefulDataLoader from train.py
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from train import StatefulDataLoader


def test_basic_iteration():
    """Test 1: Basic iteration without interruption"""
    print("\n" + "="*70)
    print("TEST 1: Basic Iteration")
    print("="*70)

    dataset = DummyDataset(size=20)
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=False,  # No shuffle for predictable order
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    all_ids = []
    for batch in dataloader:
        all_ids.extend(batch['ids'].tolist())

    expected = list(range(20))
    assert all_ids == expected, f"Expected {expected}, got {all_ids}"
    print(f"✓ Basic iteration works correctly")
    print(f"  Collected IDs: {all_ids}")
    print(f"  Samples consumed: {dataloader.get_samples_consumed()}")


def test_shuffle_reproducibility():
    """Test 2: Shuffle order is reproducible with same seed"""
    print("\n" + "="*70)
    print("TEST 2: Shuffle Reproducibility")
    print("="*70)

    dataset = DummyDataset(size=20)

    # First run
    dataloader1 = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    ids1 = []
    for batch in dataloader1:
        ids1.extend(batch['ids'].tolist())

    # Second run with same seed
    dataloader2 = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    ids2 = []
    for batch in dataloader2:
        ids2.extend(batch['ids'].tolist())

    assert ids1 == ids2, f"Shuffle order not reproducible: {ids1} != {ids2}"
    print(f"✓ Shuffle order is reproducible with same seed")
    print(f"  Run 1: {ids1}")
    print(f"  Run 2: {ids2}")


def test_mid_epoch_resume():
    """Test 3: Resume from middle of epoch without duplication"""
    print("\n" + "="*70)
    print("TEST 3: Mid-Epoch Resume (No Data Duplication)")
    print("="*70)

    dataset = DummyDataset(size=20)
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    # First run: collect 3 batches (12 samples), then save state
    first_run_ids = []
    for i, batch in enumerate(dataloader):
        first_run_ids.extend(batch['ids'].tolist())
        if i == 2:  # After 3 batches
            saved_state = dataloader.state_dict()
            print(f"  Saved state after batch {i+1}")
            print(f"    Current index: {saved_state['current_index']}")
            print(f"    Samples consumed: {saved_state['samples_consumed']}")
            break

    print(f"  First run collected: {first_run_ids}")

    # Second run: resume from saved state
    dataloader2 = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )
    dataloader2.load_state_dict(saved_state)

    second_run_ids = []
    for batch in dataloader2:
        second_run_ids.extend(batch['ids'].tolist())

    print(f"  Second run collected: {second_run_ids}")

    # Combined should be complete epoch with no duplicates
    combined_ids = first_run_ids + second_run_ids

    assert len(combined_ids) == 20, f"Expected 20 samples, got {len(combined_ids)}"
    assert len(set(combined_ids)) == 20, f"Duplicates found: {combined_ids}"
    assert set(combined_ids) == set(range(20)), f"Missing samples in combined: {combined_ids}"

    print(f"✓ Resume works correctly - no duplicates or gaps")
    print(f"  Combined IDs: {combined_ids}")
    print(f"  Total samples: {len(combined_ids)}")


def test_epoch_boundary():
    """Test 4: Handle epoch boundaries correctly"""
    print("\n" + "="*70)
    print("TEST 4: Epoch Boundary Handling")
    print("="*70)

    dataset = DummyDataset(size=20)
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    # Epoch 1
    epoch1_ids = []
    for batch in dataloader:
        epoch1_ids.extend(batch['ids'].tolist())

    print(f"  Epoch 1 shuffle order: {epoch1_ids}")

    # Reset for epoch 2
    dataloader.reset_epoch()

    # Epoch 2 - should have different shuffle order
    epoch2_ids = []
    for batch in dataloader:
        epoch2_ids.extend(batch['ids'].tolist())

    print(f"  Epoch 2 shuffle order: {epoch2_ids}")

    # Both epochs should have all samples
    assert set(epoch1_ids) == set(range(20)), "Epoch 1 missing samples"
    assert set(epoch2_ids) == set(range(20)), "Epoch 2 missing samples"

    # Shuffle order should be different between epochs
    assert epoch1_ids != epoch2_ids, "Shuffle order should change between epochs"

    print(f"✓ Epoch boundaries handled correctly")
    print(f"  Both epochs have all samples with different shuffle orders")


def test_cross_epoch_resume():
    """Test 5: Resume at epoch boundary"""
    print("\n" + "="*70)
    print("TEST 5: Cross-Epoch Resume")
    print("="*70)

    dataset = DummyDataset(size=20)
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    # Complete epoch 1
    epoch1_ids = []
    for batch in dataloader:
        epoch1_ids.extend(batch['ids'].tolist())

    print(f"  Epoch 1 completed: {len(epoch1_ids)} samples")

    # Reset for epoch 2 and collect first 2 batches
    dataloader.reset_epoch()

    epoch2_part1_ids = []
    for i, batch in enumerate(dataloader):
        epoch2_part1_ids.extend(batch['ids'].tolist())
        if i == 1:  # After 2 batches
            saved_state = dataloader.state_dict()
            print(f"  Saved state in epoch 2 after batch {i+1}")
            print(f"    Epoch: {saved_state['epoch']}")
            print(f"    Current index: {saved_state['current_index']}")
            break

    # Resume in epoch 2
    dataloader2 = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )
    dataloader2.load_state_dict(saved_state)

    epoch2_part2_ids = []
    for batch in dataloader2:
        epoch2_part2_ids.extend(batch['ids'].tolist())

    # Combined epoch 2 should be complete
    epoch2_combined = epoch2_part1_ids + epoch2_part2_ids

    assert len(epoch2_combined) == 20, f"Expected 20 samples in epoch 2, got {len(epoch2_combined)}"
    assert len(set(epoch2_combined)) == 20, f"Duplicates in epoch 2: {epoch2_combined}"

    print(f"✓ Cross-epoch resume works correctly")
    print(f"  Epoch 2 part 1: {epoch2_part1_ids}")
    print(f"  Epoch 2 part 2: {epoch2_part2_ids}")
    print(f"  Epoch 2 complete: {epoch2_combined}")


def test_gradient_accumulation_alignment():
    """Test 6: Verify correct behavior with gradient accumulation pattern"""
    print("\n" + "="*70)
    print("TEST 6: Gradient Accumulation Alignment")
    print("="*70)

    dataset = DummyDataset(size=20)
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=2,  # Small batch size
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    gradient_accumulation_steps = 4  # Accumulate 4 batches before update

    # Simulate training with gradient accumulation
    collected_ids = []
    step = 0

    for batch_idx, batch in enumerate(dataloader):
        collected_ids.extend(batch['ids'].tolist())

        # Simulate gradient accumulation
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            step += 1
            # This is where optimizer.step() would be called
            if step == 2:  # Save checkpoint after 2 optimizer steps (8 batches)
                saved_state = dataloader.state_dict()
                print(f"  Checkpoint after optimizer step {step} (batch {batch_idx+1})")
                print(f"    Samples consumed: {saved_state['samples_consumed']}")
                break

    print(f"  First run: {len(collected_ids)} samples")

    # Resume and continue
    dataloader2 = StatefulDataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )
    dataloader2.load_state_dict(saved_state)

    resumed_ids = []
    for batch in dataloader2:
        resumed_ids.extend(batch['ids'].tolist())

    # Check no duplicates
    all_ids = collected_ids + resumed_ids

    assert len(all_ids) == 20, f"Expected 20 samples, got {len(all_ids)}"
    assert len(set(all_ids)) == 20, f"Duplicates found in gradient accumulation test"

    print(f"✓ Gradient accumulation alignment works correctly")
    print(f"  Total samples: {len(all_ids)}, unique: {len(set(all_ids))}")


def test_no_shuffle():
    """Test 7: Verify behavior without shuffling"""
    print("\n" + "="*70)
    print("TEST 7: No Shuffle Mode")
    print("="*70)

    dataset = DummyDataset(size=20)
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=False,  # No shuffling
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    # Collect first 2 batches
    first_run_ids = []
    for i, batch in enumerate(dataloader):
        first_run_ids.extend(batch['ids'].tolist())
        if i == 1:
            saved_state = dataloader.state_dict()
            break

    # Resume
    dataloader2 = StatefulDataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )
    dataloader2.load_state_dict(saved_state)

    second_run_ids = []
    for batch in dataloader2:
        second_run_ids.extend(batch['ids'].tolist())

    combined = first_run_ids + second_run_ids
    expected = list(range(20))

    assert combined == expected, f"No shuffle mode failed: {combined} != {expected}"

    print(f"✓ No shuffle mode works correctly")
    print(f"  Order preserved: {combined}")


def test_edge_case_last_batch():
    """Test 8: Handle incomplete last batch correctly"""
    print("\n" + "="*70)
    print("TEST 8: Edge Case - Incomplete Last Batch")
    print("="*70)

    dataset = DummyDataset(size=23)  # Not divisible by batch_size
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=5,  # Last batch will have 3 samples
        shuffle=False,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    all_ids = []
    batch_sizes = []
    for batch in dataloader:
        batch_ids = batch['ids'].tolist()
        all_ids.extend(batch_ids)
        batch_sizes.append(len(batch_ids))

    assert len(all_ids) == 23, f"Expected 23 samples, got {len(all_ids)}"
    assert batch_sizes[-1] == 3, f"Last batch should have 3 samples, got {batch_sizes[-1]}"

    print(f"✓ Incomplete last batch handled correctly")
    print(f"  Batch sizes: {batch_sizes}")
    print(f"  Total samples: {len(all_ids)}")


def test_state_validation():
    """Test 9: Validate state compatibility checks"""
    print("\n" + "="*70)
    print("TEST 9: State Validation")
    print("="*70)

    dataset1 = DummyDataset(size=20)
    dataloader1 = StatefulDataLoader(
        dataset1,
        batch_size=4,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    # Collect some data and save state
    for i, batch in enumerate(dataloader1):
        if i == 2:
            saved_state = dataloader1.state_dict()
            break

    # Try to load into dataloader with different dataset size
    dataset2 = DummyDataset(size=30)  # Different size
    dataloader2 = StatefulDataLoader(
        dataset2,
        batch_size=4,
        shuffle=True,
        collate_fn=simple_collate_fn,
        generator=torch.Generator().manual_seed(42)
    )

    # This should raise an error
    try:
        dataloader2.load_state_dict(saved_state)
        assert False, "Should have raised ValueError for dataset size mismatch"
    except ValueError as e:
        print(f"✓ State validation works - caught expected error")
        print(f"  Error message: {str(e)}")


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*70)
    print("STATEFUL DATALOADER UNIT TESTS")
    print("="*70)

    tests = [
        test_basic_iteration,
        test_shuffle_reproducibility,
        test_mid_epoch_resume,
        test_epoch_boundary,
        test_cross_epoch_resume,
        test_gradient_accumulation_alignment,
        test_no_shuffle,
        test_edge_case_last_batch,
        test_state_validation,
    ]

    passed = 0
    failed = 0

    for test_func in tests:
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"\n✗ FAILED: {test_func.__name__}")
            print(f"  Error: {str(e)}")
            failed += 1
        except Exception as e:
            print(f"\n✗ ERROR in {test_func.__name__}: {type(e).__name__}: {str(e)}")
            failed += 1

    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed == 0:
        print("\n✓ ALL TESTS PASSED!")
    else:
        print(f"\n✗ {failed} test(s) failed")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
