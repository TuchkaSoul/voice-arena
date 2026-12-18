"""Спектральные признаки сигнала для DSP-каскада."""
from __future__ import annotations

import numpy as np
import torch

from analyzer.constants import SAMPLE_RATE

N_FFT = 1024
HOP_LENGTH = 256
N_BINS = N_FFT // 2 + 1

HF_START_HZ = 6000.0
FORMANT_LOW_HZ = 300.0
FORMANT_HIGH_HZ = 3400.0
LOW_BAND_HZ = (80.0, 1400.0)
UPPER_BAND_HZ = (1400.0, 4000.0)
ROLLOFF_RATIO = 0.85
ACTIVE_ENERGY_RATIO = 1e-3


class SpectrumAnalyzer:
    def __init__(self, device: torch.device):
        self.device = device
        self._window = torch.hann_window(N_FFT, device=device)
        self._freq_indices = (
            torch.arange(N_BINS, device=device, dtype=torch.float32)
            .unsqueeze(0)
            .unsqueeze(2)
        )

    @torch.inference_mode()
    def analyze(self, audio_np: np.ndarray) -> dict[str, float]:
        if len(audio_np) < N_FFT:
            audio_np = np.pad(audio_np, (0, N_FFT - len(audio_np)))
        tensor = torch.from_numpy(audio_np).float().unsqueeze(0).to(self.device)
        spectrum = torch.stft(
            tensor,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            window=self._window,
            return_complex=True,
        )
        mag = torch.abs(spectrum)

        bin_hz = SAMPLE_RATE / N_FFT
        start_bin = int(N_BINS * (HF_START_HZ / (SAMPLE_RATE / 2)))
        hf_mag = mag[:, start_bin:, :]
        g_mean = torch.exp(torch.mean(torch.log(hf_mag + 1e-10), dim=1))
        a_mean = torch.mean(hf_mag, dim=1)
        flatness = g_mean / (a_mean + 1e-10)

        formant_lo = int(FORMANT_LOW_HZ / bin_hz)
        formant_hi = int(FORMANT_HIGH_HZ / bin_hz)
        formant_mag = mag[:, formant_lo:formant_hi, :]
        f_g_mean = torch.exp(torch.mean(torch.log(formant_mag + 1e-10), dim=1))
        f_a_mean = torch.mean(formant_mag, dim=1)
        formant_flatness = f_g_mean / (f_a_mean + 1e-10)

        low_band_e = torch.sum(mag[:, int(LOW_BAND_HZ[0] / bin_hz) : int(LOW_BAND_HZ[1] / bin_hz), :], dim=1)
        upper_formant_e = torch.sum(
            mag[:, int(UPPER_BAND_HZ[0] / bin_hz) : int(UPPER_BAND_HZ[1] / bin_hz), :], dim=1
        )

        cum_energy = torch.cumsum(mag, dim=1)
        total_energy = cum_energy[:, -1:, :]
        mag_sum = total_energy.squeeze(1)

        rolloff_mask = cum_energy >= (ROLLOFF_RATIO * total_energy)
        rolloff_bins = torch.argmax(rolloff_mask.to(torch.uint8), dim=1).float() * bin_hz

        mean_freq = torch.sum(self._freq_indices * mag, dim=1) / (mag_sum + 1e-10)
        var_freq = (
            torch.sum(((self._freq_indices - mean_freq.unsqueeze(1)) ** 2) * mag, dim=1)
            / (mag_sum + 1e-10)
        )

        active = mag_sum > (torch.max(mag) * ACTIVE_ENERGY_RATIO)
        zero = torch.tensor(0.0, device=self.device)

        flat_valid = flatness[active]
        if flat_valid.numel() > 1:
            med_flat = torch.median(flat_valid)
            iqr_flat = torch.quantile(flat_valid, 0.75) - torch.quantile(flat_valid, 0.25)
        elif flat_valid.numel() == 1:
            med_flat = flat_valid[0]
            iqr_flat = zero
        else:
            med_flat = zero
            iqr_flat = zero

        formant_valid = formant_flatness[active]
        med_formant = torch.median(formant_valid) if formant_valid.numel() > 0 else zero

        ubr_frames = (upper_formant_e / (low_band_e + 1e-10))[active]
        med_ubr = torch.median(ubr_frames) if ubr_frames.numel() > 0 else zero

        rolloff_active = rolloff_bins[active]
        med_roll = torch.median(rolloff_active) if rolloff_active.numel() > 0 else zero

        var_active = var_freq[active]
        med_var = torch.median(var_active) if var_active.numel() > 0 else zero

        values = torch.stack([
            med_flat, med_roll, med_var, iqr_flat, med_formant, med_ubr,
        ]).cpu().tolist()

        return {
            "flatness": float(values[0]),
            "rolloff": float(values[1]),
            "spec_var": float(values[2]),
            "iqr_flat": float(values[3]),
            "formant_flat": float(values[4]),
            "upper_band_ratio": float(values[5]),
        }
