"""A small DDSP-style instrument.

A recurrent network turns pitch and loudness into the controls of a harmonic
oscillator bank plus filtered noise. All state is explicit, so one long call
and many 10 ms calls give the same result.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

from .features import HOP, SR

NOISE_BANDS = 65
FIR = 2 * (NOISE_BANDS - 1)


def _scale(x):
    """Positive output with a wide, smooth range."""
    return 2.0 * torch.sigmoid(x) ** math.log(10) + 1e-7


def _mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.LeakyReLU(0.1))


class Instrument(nn.Module):
    def __init__(self, n_harmonics=100, hidden=192):
        super().__init__()
        self.n_harmonics, self.hidden = n_harmonics, hidden
        self.in_f0, self.in_loud = _mlp(1, hidden), _mlp(1, hidden)
        self.gru = nn.GRU(2 * hidden, hidden, batch_first=True)
        self.post = _mlp(hidden + 2, hidden)
        self.to_harm = nn.Linear(hidden, 1 + n_harmonics)
        self.to_noise = nn.Linear(hidden, NOISE_BANDS)
        nn.init.constant_(self.to_noise.bias, -5.0)
        self.register_buffer("harm_idx", torch.arange(1, n_harmonics + 1).float(), persistent=False)
        self.register_buffer("window", torch.hann_window(FIR), persistent=False)

    def controls(self, midi, loud, h=None):
        """midi and loud are (batch, frames); loud is normalised to about -2..2."""
        p, l = ((midi - 60) / 24).unsqueeze(-1), loud.unsqueeze(-1)
        x, h = self.gru(torch.cat([self.in_f0(p), self.in_loud(l)], -1), h)
        x = self.post(torch.cat([x, p, l], -1))
        harm = self.to_harm(x)
        f0 = 440.0 * 2 ** ((midi - 69) / 12)
        amps = _scale(harm[..., 1:])
        # Fade harmonics out just below Nyquist so none can alias.
        room = (SR / 2 - f0.unsqueeze(-1) * self.harm_idx) / 1000
        amps = amps * room.clamp(0, 1)
        amps = amps / amps.sum(-1, keepdim=True).clamp_min(1e-7) * _scale(harm[..., :1])
        return f0, amps, _scale(self.to_noise(x)), h

    def forward(self, midi, loud, state=None, noise=None):
        """Returns (audio of shape (batch, frames * HOP), new state)."""
        b, t = midi.shape
        h, prev_f0, prev_amps, phase, tail = state or (None,) * 5
        f0, amps, bands, h = self.controls(midi, loud, h)
        if prev_f0 is None:
            prev_f0, prev_amps = f0[:, :1], amps[:, :1]
            phase = f0.new_zeros(b, 1)
            tail = f0.new_zeros(b, FIR - 1)

        ramp = torch.arange(1, HOP + 1, device=f0.device) / HOP

        start = torch.cat([prev_f0, f0[:, :-1]], 1).unsqueeze(2)
        f0_samples = (start + (f0.unsqueeze(2) - start) * ramp).flatten(1)
        turns = phase + torch.cumsum(f0_samples / SR, 1)
        # Wrapping keeps float32 phase accurate however long the note lasts.
        turns = turns - torch.floor(turns)
        angles = 2 * math.pi * turns.unsqueeze(-1) * self.harm_idx
        waves = torch.sin(angles).view(b, t, HOP, -1)
        start = torch.cat([prev_amps, amps[:, :-1]], 1)
        # Same as interpolating every amplitude per sample, with far less memory.
        audio = torch.einsum("bthk,btk->bth", waves, start)
        audio = audio + torch.einsum("bthk,btk->bth", waves, amps - start) * ramp
        audio = audio.flatten(1)

        if noise is None:
            noise = torch.rand(b, t * HOP, device=f0.device) * 2 - 1
        fir = torch.roll(torch.fft.irfft(torch.complex(bands, torch.zeros_like(bands))), FIR // 2, -1)
        fir = fir * self.window
        n = HOP + FIR - 1
        size = 1024
        hiss = torch.fft.irfft(
            torch.fft.rfft(noise.view(b, t, HOP), size) * torch.fft.rfft(fir, size), size
        )[..., :n]
        total = t * HOP + FIR - 1
        hiss = F.fold(hiss.transpose(1, 2), (1, total), (1, n), stride=(1, HOP)).view(b, total)
        hiss = torch.cat([hiss[:, : FIR - 1] + tail, hiss[:, FIR - 1 :]], 1)

        out = audio + hiss[:, : t * HOP]
        return out, (h, f0[:, -1:], amps[:, -1:], turns[:, -1:], hiss[:, t * HOP :])


def save(path, model, meta):
    torch.save(
        {
            "config": {"n_harmonics": model.n_harmonics, "hidden": model.hidden},
            "weights": {k: v.cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        path,
    )


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = Instrument(**data["config"])
    model.load_state_dict(data["weights"])
    return model.eval(), data["meta"]
