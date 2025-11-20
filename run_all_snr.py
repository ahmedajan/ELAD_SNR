#!/usr/bin/env python3
"""
ELAD-SVDSR SNR Analysis Wrapper
Computes all three SNR metrics (Basic SNR, SegSNR, fwSNR) for audio files.
"""

import argparse
import sys
import os
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import get_window
from scipy.fftpack import fft


def estimate_snr_weighted(audio_signal, base_sigma=1.2, min_segment_length=500, max_segment_length=1500, adaptive_factor=0.01):
    """
    Estimating the Signal-to-Noise Ratio (SNR) of a given speech signal using weighted adaptive smoothing.
    """
    if len(audio_signal.shape) > 1:
        audio_signal = np.mean(audio_signal, axis=1)

    normalized_signal = audio_signal / np.max(np.abs(audio_signal))
    power_signal = np.mean(normalized_signal ** 2)
    max_signal_value = np.max(np.abs(normalized_signal))
    adaptive_noise_threshold = adaptive_factor * max_signal_value

    smoothed_signal = np.zeros_like(normalized_signal)
    total_samples = len(normalized_signal)
    pos = 0

    while pos < total_samples:
        segment_length = np.random.randint(min_segment_length, max_segment_length)
        end = min(pos + segment_length, total_samples)
        segment = normalized_signal[pos:end]
        segment_power = np.abs(segment).mean()

        if segment_power < adaptive_noise_threshold:
            local_sigma = base_sigma + 3
        else:
            local_sigma = base_sigma

        smoothed_signal[pos:end] = gaussian_filter1d(segment, sigma=local_sigma)
        pos = end

    noise = normalized_signal - smoothed_signal
    power_noise = np.mean(noise ** 2)
    snr = 10 * np.log10(power_signal / power_noise)

    return snr


def calculate_segmental_snr_high(audio_signal, base_sigma=1.0, segment_length=1000, adaptive_factor=0.005, smoothing_weight=5):
    """
    Calculating the Segmental SNR (SegSNR) of a given speech signal.
    """
    if len(audio_signal.shape) > 1:
        audio_signal = np.mean(audio_signal, axis=1)

    normalized_signal = audio_signal / np.max(np.abs(audio_signal))
    max_signal_value = np.max(np.abs(normalized_signal))
    adaptive_noise_threshold = adaptive_factor * max_signal_value

    total_samples = len(normalized_signal)
    num_segments = total_samples // segment_length

    segment_snr_list = []
    segment_weights = []

    for i in range(num_segments):
        start = i * segment_length
        end = start + segment_length
        segment = normalized_signal[start:end]
        segment_power = np.abs(segment).mean()

        if segment_power < adaptive_noise_threshold:
            local_sigma = base_sigma + smoothing_weight
        else:
            local_sigma = base_sigma

        smoothed_segment = gaussian_filter1d(segment, sigma=local_sigma)
        noise = segment - smoothed_segment
        power_signal = np.mean(segment ** 2)
        power_noise = np.mean(noise ** 2)
        segment_snr = 10 * np.log10(power_signal / power_noise)
        segment_snr_list.append(segment_snr)

        weight = power_signal / (power_signal + power_noise)
        segment_weights.append(weight)

    seg_snr = np.average(segment_snr_list, weights=segment_weights)
    return seg_snr


def apply_a_weighting(num_freqs, fs):
    """
    Applying A-weighting to the frequency components.
    """
    freqs = np.linspace(0, fs / 2, num_freqs)
    ra = ((12200 ** 2) * (freqs ** 4)) / ((freqs ** 2 + 20.6 ** 2) * np.sqrt((freqs ** 2 + 107.7 ** 2) * (freqs ** 2 + 737.9 ** 2)) * (freqs ** 2 + 12200 ** 2))
    a_weighting = 20 * np.log10(np.maximum(ra, 1e-12)) + 2.00
    a_weighting = np.maximum(a_weighting, -80)
    return np.interp(np.linspace(0, fs / 2, num_freqs), freqs, a_weighting)


def calculate_frequency_weighted_snr(audio_signal, fs, base_sigma=1.0, segment_length=1000, adaptive_factor=0.005, smoothing_weight=5, weighting_function='A'):
    """
    Calculating the Frequency-Weighted SNR (FWSNR) of a given speech signal.
    """
    if len(audio_signal.shape) > 1:
        audio_signal = np.mean(audio_signal, axis=1)

    normalized_signal = audio_signal / np.max(np.abs(audio_signal))
    max_signal_value = np.max(np.abs(normalized_signal))
    adaptive_noise_threshold = adaptive_factor * max_signal_value

    total_samples = len(normalized_signal)
    num_segments = total_samples // segment_length

    frequency_snr_list = []

    for i in range(num_segments):
        start = i * segment_length
        end = start + segment_length
        segment = normalized_signal[start:end]
        segment_power = np.abs(segment).mean()

        if segment_power < adaptive_noise_threshold:
            local_sigma = base_sigma + smoothing_weight
        else:
            local_sigma = base_sigma

        smoothed_segment = gaussian_filter1d(segment, sigma=local_sigma)
        noise = segment - smoothed_segment

        window = get_window('hann', segment_length)
        fft_signal = np.abs(fft(segment * window))
        fft_noise = np.abs(fft(noise * window))

        if weighting_function == 'A':
            freq_weight = apply_a_weighting(len(fft_signal), fs)

        freq_snr = 10 * np.log10(np.maximum(fft_signal ** 2, 1e-12) / np.maximum(fft_noise ** 2, 1e-12))
        weighted_snr = np.mean(freq_snr * freq_weight)
        frequency_snr_list.append(weighted_snr)

    fw_snr = np.mean(frequency_snr_list)
    return np.abs(fw_snr)


def main():
    parser = argparse.ArgumentParser(
        description='Compute all SNR metrics for audio files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_all_snr.py --input audio.wav
  python run_all_snr.py --input audio.wav --verbose
        """
    )

    parser.add_argument('-i', '--input', required=True, help='Input audio file path (WAV format)')
    parser.add_argument('-v', '--verbose', action='store_true', help='Print detailed information')

    args = parser.parse_args()

    # Check if file exists
    if not os.path.exists(args.input):
        print(f"Error: File '{args.input}' not found.")
        sys.exit(1)

    try:
        # Load audio file
        if args.verbose:
            print(f"Loading audio file: {args.input}")

        audio_signal, fs = sf.read(args.input)

        if args.verbose:
            print(f"Sample rate: {fs} Hz")
            print(f"Duration: {len(audio_signal)/fs:.2f} seconds")
            if len(audio_signal.shape) > 1:
                print(f"Channels: {audio_signal.shape[1]} (will be converted to mono)")
            else:
                print("Channels: 1 (mono)")
            print("\nCalculating SNR metrics...\n")

        # Calculate all three SNR metrics
        basic_snr = estimate_snr_weighted(audio_signal)
        seg_snr = calculate_segmental_snr_high(audio_signal)
        fw_snr = calculate_frequency_weighted_snr(audio_signal, fs)

        # Print results
        print("=" * 50)
        print("SNR Analysis Results")
        print("=" * 50)
        print(f"Basic SNR:                  {basic_snr:>10.2f} dB")
        print(f"Segmental SNR (SegSNR):     {seg_snr:>10.2f} dB")
        print(f"Frequency-Weighted SNR:     {fw_snr:>10.2f} dB")
        print("=" * 50)

        if args.verbose:
            print("\nQuality Assessment:")
            if basic_snr >= 42:
                print("✓ Exceeds high-precision threshold (≥42 dB)")
            elif basic_snr >= 30:
                print("✓ Meets acceptable threshold (≥30 dB)")
            else:
                print("⚠ Below recommended threshold for speech applications")

        return 0

    except Exception as e:
        print(f"Error processing audio file: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
