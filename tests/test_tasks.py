import pytest
import torch

from tco.tasks import IGNORE, READ, WRITE, make_batch


def reference(B, T, n_keys, n_vals, zipf, seed):
    """Loop version of make_batch: the v1 generator plus the others count."""
    gen = torch.Generator().manual_seed(seed)
    op = torch.multinomial(torch.tensor([0.3, 0.3, 0.4]), B * T, replacement=True, generator=gen).view(B, T)
    if zipf > 0:
        kp = (torch.arange(n_keys) + 1.0) ** -zipf
        key = torch.multinomial(kp, B * T, replacement=True, generator=gen).view(B, T)
    else:
        key = torch.randint(n_keys, (B, T), generator=gen)
    val = torch.randint(n_vals, (B, T), generator=gen)
    target, depth, age, others = (torch.full((B, T), -100), *(torch.zeros(B, T, dtype=torch.long) for _ in range(3)))
    for b in range(B):
        state, count, last, writes, at_last = {}, {}, {}, 0, {}
        for t in range(T):
            k = key[b, t].item()
            if op[b, t] == READ and k not in state:
                op[b, t] = WRITE
            if op[b, t] == WRITE:
                writes += 1
                state[k], count[k], last[k], at_last[k] = val[b, t].item(), count.get(k, 0) + 1, t, writes
            elif op[b, t] == READ:
                target[b, t], depth[b, t], age[b, t] = state[k], count[k], t - last[k]
                others[b, t] = writes - at_last[k]
    val_in = torch.where(op == READ, n_vals, val)
    return op, key, val_in, target, depth, age, others


@pytest.mark.parametrize("zipf", [0.0, 1.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_vectorized_matches_loop(zipf, seed):
    got = make_batch(3, 200, 5, 7, zipf=zipf, gen=torch.Generator().manual_seed(seed))
    ref = reference(3, 200, 5, 7, zipf, seed)
    for g, r in zip(got, ref):
        assert torch.equal(g, r)


def test_zipf_makes_low_keys_frequent():
    _, key, *_ = make_batch(8, 1000, 16, 4, zipf=1.0, gen=torch.Generator().manual_seed(0))
    counts = torch.bincount(key.flatten(), minlength=16)
    assert counts[0] > 5 * counts[15]


def test_ops_are_valid():
    op, *_ = make_batch(4, 64, 3, 3, gen=torch.Generator().manual_seed(0))
    assert set(op.unique().tolist()) <= {WRITE, READ, IGNORE}
