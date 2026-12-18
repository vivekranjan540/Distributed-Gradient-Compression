"""Gradient compressor: threshold selection + per-bin INT8 quantization + residual.

For a flattened gradient G and the residual R kept from the previous step:

    U   = G + R                               corrected gradient
    M_b = max |U_i| over bin b                per-bin maximum
    keep i  if |U_i| >= alpha * M_b           threshold selection (both signs)
    s_b = M_b / 127                           per-bin scale
    q_i = clip(round(U_i / s_b), -127, 127)   INT8 value
    U^_i = q_i * s_b if kept, else 0          reconstruction
    R'  = U - U^                              residual for the next step

Packet: INT32 indices, INT8 values, one FP32 scale per bin.
Size: C = 5K + 4B bytes (K kept values, B bins).

The method is inspired by the ADL compression of Singh et al., IEEE TCE 2026.
That paper keeps an entry when (residue + 2*W) >= Grmax; with a zero residual this
only ever keeps positive gradients, so this implementation uses |U| >= alpha*M_b.
"""
from dataclasses import dataclass

import torch


@dataclass
class CompressedPacket:
    original_size: int
    bin_size: int
    indices: torch.Tensor   # int32, positions of kept values
    values: torch.Tensor    # int8, quantized kept values
    scales: torch.Tensor    # float32, one per bin

    def num_bytes(self):
        return 4 * self.indices.numel() + self.values.numel() + 4 * self.scales.numel()


def compress(gradient, residual, bin_size=16, alpha=0.5):
    """Compress one gradient. Returns (packet, new_residual)."""
    g = gradient.detach().flatten().float()
    u = g + residual
    n = u.numel()
    num_bins = (n + bin_size - 1) // bin_size

    padded = torch.zeros(num_bins * bin_size)
    padded[:n] = u
    bins = padded.view(num_bins, bin_size)

    bin_max = bins.abs().max(dim=1).values                       # M_b
    scales = torch.where(bin_max > 0, bin_max / 127.0, torch.ones_like(bin_max))
    keep = (bins.abs() >= alpha * bin_max.unsqueeze(1)) & (bin_max.unsqueeze(1) > 0)
    keep = keep.flatten()[:n]

    indices = keep.nonzero().flatten()
    bin_of = indices // bin_size
    q = torch.clamp(torch.round(u[indices] / scales[bin_of]), -127, 127).to(torch.int8)

    packet = CompressedPacket(n, bin_size, indices.to(torch.int32), q, scales)
    new_residual = u - decompress(packet)
    return packet, new_residual


def decompress(packet):
    """Rebuild a dense gradient; positions that were not sent stay zero."""
    out = torch.zeros(packet.original_size)
    idx = packet.indices.long()
    out[idx] = packet.values.float() * packet.scales[idx // packet.bin_size]
    return out


def relative_l2_error(original, reconstructed):
    norm = original.norm()
    return (original - reconstructed).norm().item() / norm.item() * 100 if norm > 0 else 0.0
