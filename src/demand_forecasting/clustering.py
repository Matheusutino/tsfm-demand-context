"""Soft-DTW divergence and candidate k-medoids used by the current studies."""
import numpy as np
def temporal_series(y, cutoff, window_periods, bin_periods):
    hist = y[:, cutoff - window_periods:cutoff]
    hist = hist.reshape(len(y), window_periods // bin_periods, bin_periods).sum(axis=2)
    z = np.log1p(hist)
    mu, sd = z.mean(axis=1, keepdims=True), z.std(axis=1, keepdims=True)
    return np.where(sd > 1e-8, (z - mu) / np.maximum(sd, 1e-8), 0.0)

def kmedoids(d, lm, k, rng, n_init, max_iter):
    """K-Medoids (alternating) on an n x M matrix, medoids restricted to the M candidates.
    lm: row positions of the candidates, so d[lm] is the candidate-candidate matrix."""
    n, m = d.shape
    k = min(k, m)
    if k <= 1:
        return np.zeros(n, dtype=int), float(d.min(axis=1).sum()) if m else 0.0
    best = (None, np.inf)
    for _ in range(n_init):
        med = [int(rng.integers(m))]
        nearest = d[lm, med[0]].astype(np.float64)
        while len(med) < k:
            p = nearest ** 2
            p[med] = 0
            if p.sum() <= 0:
                cand = [c for c in range(m) if c not in med]
                nxt = int(rng.choice(cand))
            else:
                nxt = int(rng.choice(m, p=p / p.sum()))
            med.append(nxt)
            nearest = np.minimum(nearest, d[lm, nxt])
        med = np.array(med)
        for _ in range(max_iter):
            labels = np.argmin(d[:, med], axis=1)
            new = med.copy()
            for c in range(len(med)):
                members = labels == c
                if members.any():
                    new[c] = int(np.argmin(d[members].sum(axis=0)))
            if np.array_equal(np.sort(new), np.sort(med)):
                break
            med = new
        labels = np.argmin(d[:, med], axis=1)
        cost = float(d[np.arange(n), med[labels]].sum())
        if cost < best[1]:
            best = (labels, cost)
    labels = np.unique(best[0], return_inverse=True)[1]
    return labels, best[1]
def soft_dtw_pairs(x, y, gamma):
    """Batched Soft-DTW value for aligned pairs x[b], y[b] (tslearn recursion)."""
    import torch
    b, m = x.shape
    n = y.shape[1]
    prev = torch.full((b, n + 1), float("inf"), dtype=x.dtype, device=x.device)
    prev[:, 0] = 0
    for i in range(1, m + 1):
        cur = torch.full((b, n + 1), float("inf"), dtype=x.dtype, device=x.device)
        xi = x[:, i - 1]
        for j in range(1, n + 1):
            r = torch.stack((prev[:, j - 1], prev[:, j], cur[:, j - 1]), dim=1)
            cur[:, j] = (xi - y[:, j - 1]) ** 2 - gamma * torch.logsumexp(-r / gamma, dim=1)
        prev = cur
    return prev[:, n]

def sdtw_divergence(series, rows, cols, gamma, device="cuda", chunk=4_000_000):
    """Normalized divergence D(x,y)=sdtw(x,y)-(sdtw(x,x)+sdtw(y,y))/2, clipped at 0."""
    import torch
    x = torch.as_tensor(np.asarray(series), dtype=torch.float64, device=device)
    selfterm = torch.empty(len(x), dtype=torch.float64, device=device)
    for s in range(0, len(x), chunk):
        selfterm[s:s + chunk] = soft_dtw_pairs(x[s:s + chunk], x[s:s + chunk], gamma)
    out = np.empty(len(rows), dtype=np.float64)
    for s in range(0, len(rows), chunk):
        r = torch.as_tensor(rows[s:s + chunk], device=device)
        c = torch.as_tensor(cols[s:s + chunk], device=device)
        v = soft_dtw_pairs(x[r], x[c], gamma) - 0.5 * (selfterm[r] + selfterm[c])
        out[s:s + chunk] = v.clamp_min(0).cpu().numpy()
    return out
def recent_series(y, cutoff, window, bin_periods):
    if window % bin_periods:
        raise ValueError("window must be a multiple of bin_periods")
    return temporal_series(y, cutoff, window, bin_periods)

def distance_matrix(series, gamma, device="cuda", chunk=1_000_000):
    """Exact symmetric N x N Soft-DTW divergence (float32, zero diagonal)."""
    rows, cols = np.triu_indices(len(series), 1)
    d = np.zeros((len(series), len(series)), dtype=np.float32)
    d[rows, cols] = sdtw_divergence(series, rows, cols, gamma, device, chunk)
    d[cols, rows] = d[rows, cols]
    return d

def cluster(distance, k, seed, n_init, max_iter):
    """K-medoids over every product; the seed only changes the initialization."""
    return kmedoids(distance, np.arange(len(distance)), k, np.random.default_rng(seed + k), n_init, max_iter)[0]

def separate_groups(n_left_out, n_clustered, k, seed, cutoff):
    """Balanced random groups of the products left out, no larger than the mean clustered group.

    The draw is the same for every arm.
    """
    size = max(1, int(np.ceil(n_clustered / k)))
    groups = np.arange(n_left_out) % max(1, int(np.ceil(n_left_out / size)))
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(cutoff), int(k), 977])).permutation(groups)

def isolate_inactive(labels, active):
    """Full-length labels: clustered products (`active`) keep their groups, each other product is alone."""
    out = np.empty(len(active), dtype=np.int64)
    out[active] = labels
    out[~active] = (labels.max()+1 if len(labels) else 0) + np.arange((~active).sum())
    return out
