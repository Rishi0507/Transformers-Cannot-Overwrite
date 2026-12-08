import torch
import torch.nn.functional as F

WRITE, READ, IGNORE = 0, 1, 2


def make_batch(B, T, n_keys, n_vals, p_write=0.3, p_read=0.3, zipf=0.0, gen=None):
    """K-register stream. Each token is (op, key, value).

    WRITE sets register[key] = value. READ asks for register[key]. IGNORE changes nothing.
    zipf > 0 draws key k with probability proportional to (k + 1) ** -zipf.
    Returns op, key, val_in, target (-100 off reads) and, at reads only:
    depth (writes so far to the read key), age (tokens since its last write),
    others (writes to other keys since its last write).
    """
    probs = torch.tensor([p_write, p_read, 1.0 - p_write - p_read])
    op = torch.multinomial(probs, B * T, replacement=True, generator=gen).view(B, T)
    if zipf > 0:
        kp = (torch.arange(n_keys) + 1.0) ** -zipf
        key = torch.multinomial(kp, B * T, replacement=True, generator=gen).view(B, T)
    else:
        key = torch.randint(n_keys, (B, T), generator=gen)
    val = torch.randint(n_vals, (B, T), generator=gen)

    hot = F.one_hot(key, n_keys).bool()  # (B, T, K)
    # the first read or write of each key; a read of an unset key becomes a write
    used = hot & (op != IGNORE)[..., None]
    first = (used & (used.cumsum(1) == 1)).any(-1)
    op = torch.where(first & (op == READ), WRITE, op)
    w, r = op == WRITE, op == READ

    wk = hot & w[..., None]
    t = torch.arange(T)
    last = torch.where(wk, t[None, :, None], -1).cummax(1).values  # last write to each key, <= t
    last = last.gather(-1, key[..., None]).squeeze(-1)
    depth = wk.long().cumsum(1).gather(-1, key[..., None]).squeeze(-1)
    W = w.long().cumsum(1)
    lc = last.clamp(min=0)
    target = torch.where(r, val.gather(1, lc), -100)
    zero = torch.zeros_like(depth)
    depth = torch.where(r, depth, zero)
    age = torch.where(r, t - last, zero)
    others = torch.where(r, W - W.gather(1, lc), zero)
    val_in = torch.where(r, n_vals, val)
    return op, key, val_in, target, depth, age, others
