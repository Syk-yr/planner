import torch

def detached_integral(u, detach_window_size):
    """Cumulative position with gradients limited to the last W increments.

    Supports [..., T, D]; forward values equal torch.cumsum(u, dim=-2).
    """
    if u.ndim < 2:
        raise ValueError("increments must have time and coordinate dimensions")
    if isinstance(detach_window_size, bool) or int(detach_window_size) != detach_window_size or detach_window_size < 1:
        raise ValueError("detach_window_size must be a positive integer")
    window = int(detach_window_size)
    cumulative = torch.cumsum(u, dim=-2)
    if window >= u.shape[-2]:
        return cumulative
    past = torch.cat([torch.zeros_like(cumulative[..., :window, :]),
                      cumulative[..., :-window, :]], dim=-2)
    return cumulative - past + past.detach()
