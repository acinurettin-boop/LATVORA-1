"""Four causal summaries of the target's visible, volatility-standardised returns."""
import torch


def path_signatures(x: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Return [move5, downside energy21, log variance ratio8/60, serial energy21].

    The serial energy has 21 *pairs*, so it reads up to 22 bars. Padding
    and missing bars contribute neither energy nor observations.
    """
    # Accumulate squared returns in at least float32 even for a half-precision network.
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    mask = observed.bool()
    ret = torch.where(mask, x, torch.zeros_like(x))
    sq = ret.square()
    n5 = mask[:, -5:].sum(1)
    move5 = torch.where(n5 >= 3, ret[:, -5:].sum(1) / n5.clamp_min(1).to(x.dtype).sqrt(), 0.)
    recent = ret[:, -21:]
    downside = (recent.clamp_max(0.).square().sum(1) + 2.) / (sq[:, -21:].sum(1) + 4.)
    fast = (sq[:, -8:].sum(1) + 4.) / (mask[:, -8:].sum(1) + 4.)
    slow = (sq[:, -60:].sum(1) + 8.) / (mask[:, -60:].sum(1) + 8.)
    window = ret[:, -22:]
    valid = mask[:, -22:]
    pair = valid[:, :-1] & valid[:, 1:]
    left, right = window[:, :-1], window[:, 1:]
    cross = torch.where(pair, left * right, 0.).sum(1)
    energy = torch.where(pair, left.square() + right.square(), 0.).sum(1)
    return torch.stack((move5, downside, torch.log(fast / slow), 2. * cross / (energy + 8.)), dim=1)


LOGSIG_WINDOW = 21
LOGSIG_DIM = 12          # depth-2 log-signature of the 3-channel (time, lead, lag) path: 3 + 9


LYNDON_DIM = 6         # 3 first-level coordinates and 3 independent brackets
LOGSIG_WIDTH = {"": 0, "logsig": LOGSIG_DIM, "logsig_lyndon": LYNDON_DIM}


def logsig_features(x: torch.Tensor, observed: torch.Tensor, *, hall_basis: bool = False) -> torch.Tensor:
    """Depth-2 log-signature of the time-augmented lead-lag path of the last 21 cumulated standardised returns
    (missing bars add 0), squashed by tanh(./4): level 1 = move and duration, level 2 = Levy areas (leverage /
    quadratic variation). Opt-in: net.path_signature_kind = "logsig"."""
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    r = torch.where(observed.bool(), x, torch.zeros_like(x))[:, -LOGSIG_WINDOW:]
    path = torch.cat((torch.zeros_like(r[:, :1]), r.cumsum(1)), 1).unsqueeze(-1)       # [B, 22, 1]
    ll = lead_lag(path)                                                                # [B, 43, 2]
    # A compact readout encodes elapsed bars. Preserve old artifacts' unit-duration paths.
    if hall_basis:
        t = torch.arange(ll.shape[1], dtype=ll.dtype, device=ll.device) / (2 * LOGSIG_WINDOW)
    else:
        t = torch.linspace(0.0, 1.0, ll.shape[1], dtype=ll.dtype, device=ll.device)
    full = torch.cat((t.expand(ll.shape[0], -1).unsqueeze(-1), ll), -1)
    return torch.tanh(truncated_log_signature(full, 2, hall_basis=hall_basis) / 4.0)


def signature_scale_term(x: torch.Tensor, observed: torch.Tensor, horizons: torch.Tensor,
                         weight: torch.Tensor) -> torch.Tensor:
    """Learn a current scale correction and how it changes toward longer horizons. A weight with 4 + LOGSIG_DIM rows
    also reads the log-signature features (net.path_signature_kind = "logsig")."""
    state = path_signatures(x, observed)
    # Center the neutral state without adding a learnable unconditional bias.
    features = torch.stack(((state[:, 0] / 2.).tanh(), 2. * state[:, 1] - 1.,
                            state[:, 2].tanh(), state[:, 3]), dim=1)
    if weight.shape[0] != 4:
        compact = weight.shape[0] == 4 + LYNDON_DIM
        extra = logsig_features(x, observed, hall_basis=compact)
        features = torch.cat((features, extra.to(features.dtype)), 1)
    base, term = (features.to(weight.dtype) @ weight).unbind(1)
    return base[:, None] + term[:, None] * (1. - horizons.clamp_min(1).rsqrt())


# --- truncated log-signature (opt-in research feature; arXiv:2507.23392) ----------------------------------------------
def lead_lag(path: torch.Tensor) -> torch.Tensor:
    """Lead-lag transform [B, L, c] -> [B, 2L-1, 2c]: the lead moves first, then the lag catches up, so the level-2
    signature carries the quadratic variation of every channel."""
    lead = path.repeat_interleave(2, dim=1)[:, 1:]
    lag = path.repeat_interleave(2, dim=1)[:, :-1]
    return torch.cat((lead, lag), -1)


def truncated_signature(path: torch.Tensor, depth: int = 3):
    """Signature levels 1..depth (depth <= 3) of the piecewise-linear path [B, L, c], vectorised over L by Chen's
    identity: S2 = sum_k X_{<k} (x) dX_k + dX_k(x)dX_k / 2, S3 = sum_k S2_{<k} (x) dX_k + X_{<k}(x)dX_k(x)dX_k / 2
    + dX_k^(x)3 / 6 (X_{<k} = X_{k-1} - X_0)."""
    if depth not in (1, 2, 3):
        raise ValueError("depth must be 1, 2 or 3")
    dx = path[:, 1:] - path[:, :-1]                                          # [B, n, c]
    s1 = dx.sum(1)
    if depth == 1:
        return (s1,)
    x0 = torch.cumsum(dx, 1) - dx                                              # X_{k-1} - X_0
    outer = dx.unsqueeze(-1) * dx.unsqueeze(-2)                                 # [B, n, c, c]
    inc2 = x0.unsqueeze(-1) * dx.unsqueeze(-2) + 0.5 * outer
    s2 = inc2.sum(1)
    if depth == 2:
        return s1, s2
    s2_before = torch.cumsum(inc2, 1) - inc2
    inc3 = (s2_before.unsqueeze(-1) * dx[:, :, None, None, :]
            + 0.5 * x0[:, :, :, None, None] * outer.unsqueeze(-3)
            + outer.unsqueeze(-1) * dx[:, :, None, None, :] / 6.0)
    return s1, s2, inc3.sum(1)


def truncated_log_signature(path: torch.Tensor, depth: int = 3, *, hall_basis: bool = False) -> torch.Tensor:
    """Tensor-algebra log of the truncated signature, flattened [B, c + c^2 (+ c^3)]: level 2 is the Levy area
    (antisymmetric part), level 3 the bracket terms. log S = A - A^2/2 + A^3/3 with A = S - 1."""
    if hall_basis and depth > 2:
        raise ValueError("compact brackets are implemented only through depth 2")
    sig = truncated_signature(path, depth)
    a1 = sig[0]
    out = [a1]
    if depth >= 2:
        a11 = a1.unsqueeze(-1) * a1.unsqueeze(-2)
        area = sig[1] - 0.5 * a11
        if hall_basis:
            i, j = torch.triu_indices(*area.shape[-2:], offset=1, device=area.device)
            out.append(area[:, i, j])
        else:
            out.append(area.flatten(1))
    if depth == 3:
        a2 = sig[1]
        l3 = (sig[2] - 0.5 * (a1[:, :, None, None] * a2.unsqueeze(1) + a2.unsqueeze(-1) * a1[:, None, None, :])
              + a11.unsqueeze(-1) * a1[:, None, None, :] / 3.0)
        out.append(l3.flatten(1))
    return torch.cat(out, -1)
