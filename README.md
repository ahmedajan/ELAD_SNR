# ELAD-SVDSR Audio Quality Analysis Tools

Signal-to-Noise Ratio (SNR) calculation scripts for the Extended-Length Audio Dataset for Synthetic Voice Detection and Speaker Recognition (ELAD-SVDSR).

## Overview

This repository contains tools for computing three types of SNR measurements used to assess audio quality in the ELAD-SVDSR dataset:

- **Basic SNR**: Weighted adaptive signal-to-noise ratio calculation
- **Segmental SNR (SegSNR)**: Segment-wise SNR analysis with dynamic noise suppression
- **Frequency-Weighted SNR (fwSNR)**: A-weighted frequency-domain SNR analysis

Additionally, a MATLAB script for audio segmentation is provided for preprocessing.

## Repository Structure

```
ELAD_SNR/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── run_all_snr.py                   # Wrapper script to run all SNR calculations
├── basic_SNR.py                     # Basic SNR calculation
├── basic_SNR.ipynb                  # Jupyter notebook for basic SNR
├── segmented_SNR.py                 # Segmental SNR calculation
├── segmented_SNR.ipynb              # Jupyter notebook for segmental SNR
├── frequency_weighted_SNR.py        # Frequency-weighted SNR calculation
├── frequency_weighted_SNR.ipynb     # Jupyter notebook for frequency-weighted SNR
└── audio_Segmentation.m             # MATLAB script for audio segmentation
```

## Prerequisites

### Python Environment
- Python 3.7 or higher
- Required packages (install via `requirements.txt`):
  - numpy
  - scipy
  - soundfile

### MATLAB (Optional)
- MATLAB R2016b or higher (only required for `audio_Segmentation.m`)
- Signal Processing Toolbox

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd ELAD_SNR
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start: Run All SNR Calculations

Use the wrapper script to compute all three SNR metrics for your audio file:

```bash
python run_all_snr.py --input your_audio_file.wav
```

**Output:**
```
Basic SNR: 57.23 dB
Segmental SNR (SegSNR): 55.67 dB
Frequency-Weighted SNR (fwSNR): 56.12 dB
```

### Individual Scripts

#### 1. Basic SNR Calculation

Computes weighted adaptive SNR using Gaussian smoothing with dynamic segment lengths.

**Command Line:**
```bash
python basic_SNR.py --input your_audio_file.wav
```

**Python API:**
```python
from basic_SNR import estimate_snr_weighted
import soundfile as sf

audio_signal, fs = sf.read('your_audio_file.wav')
snr = estimate_snr_weighted(audio_signal)
print(f"SNR: {snr:.2f} dB")
```

**Parameters:**
- `base_sigma`: Base standard deviation for Gaussian smoothing (default: 1.2)
- `min_segment_length`: Minimum samples per segment (default: 500)
- `max_segment_length`: Maximum samples per segment (default: 1500)
- `adaptive_factor`: Noise detection factor (default: 0.01)

#### 2. Segmental SNR (SegSNR)

Computes segment-wise SNR with weighted averaging across all segments.

**Command Line:**
```bash
python segmented_SNR.py --input your_audio_file.wav
```

**Python API:**
```python
from segmented_SNR import calculate_segmental_snr_high
import soundfile as sf

audio_signal, fs = sf.read('your_audio_file.wav')
seg_snr = calculate_segmental_snr_high(audio_signal)
print(f"Segmental SNR: {seg_snr:.2f} dB")
```

**Parameters:**
- `base_sigma`: Base standard deviation for Gaussian smoothing (default: 1.0)
- `segment_length`: Samples per segment (default: 1000)
- `adaptive_factor`: Noise detection factor (default: 0.005)
- `smoothing_weight`: Weight for noise-dominant regions (default: 5)

#### 3. Frequency-Weighted SNR (fwSNR)

Computes SNR with A-weighting applied in the frequency domain, emphasizing frequencies critical for speech (500 Hz - 6 kHz).

**Command Line:**
```bash
python frequency_weighted_SNR.py --input your_audio_file.wav
```

**Python API:**
```python
from frequency_weighted_SNR import calculate_frequency_weighted_snr
import soundfile as sf

audio_signal, fs = sf.read('your_audio_file.wav')
fw_snr = calculate_frequency_weighted_snr(audio_signal)
print(f"Frequency-Weighted SNR: {fw_snr:.2f} dB")
```

**Parameters:**
- `base_sigma`: Base standard deviation for Gaussian smoothing (default: 1.0)
- `segment_length`: Samples per segment (default: 1000)
- `adaptive_factor`: Noise detection factor (default: 0.005)
- `smoothing_weight`: Weight for noise-dominant regions (default: 5)
- `weighting_function`: Frequency weighting type (default: 'A')

#### 4. Audio Segmentation (MATLAB)

Segments a 30-second audio file into ten 3-second clips with predefined names.

**Usage:**
```matlab
% Run in MATLAB
audio_Segmentation
```

The script will:
1. Open a file dialog to select a WAV file
2. Extract or pad audio to exactly 30 seconds
3. Split into 10 segments of 3 seconds each
4. Save segments with names: `flower.wav`, `frog.wav`, `bike.wav`, `car.wav`, `fork.wav`, `cinnamon.wav`, `pizza.wav`, `broccoli.wav`, `chair.wav`, `bear.wav`

### Jupyter Notebooks

Interactive Jupyter notebooks are provided for exploratory analysis:

```bash
jupyter notebook basic_SNR.ipynb
jupyter notebook segmented_SNR.ipynb
jupyter notebook frequency_weighted_SNR.ipynb
```

## Methodology

### Basic SNR

Uses weighted adaptive smoothing with dynamic segment lengths to estimate signal and noise components. The algorithm:
1. Normalizes the input audio signal
2. Applies adaptive Gaussian smoothing with segment-dependent sigma
3. Estimates noise by subtracting smoothed signal from original
4. Computes SNR as the ratio of signal power to noise power

### Segmental SNR (SegSNR)

Divides audio into fixed-length segments and computes weighted average SNR:
1. Segments the audio into fixed-length frames
2. Applies adaptive smoothing based on segment power
3. Computes SNR for each segment
4. Weights segments based on signal dominance
5. Returns weighted average across all segments

### Frequency-Weighted SNR (fwSNR)

Applies A-weighting in the frequency domain to emphasize speech-relevant frequencies:
1. Segments audio and applies adaptive smoothing
2. Computes FFT for signal and noise in each segment
3. Applies A-weighting curve (IEC 61672-1:2013 approximation)
4. Calculates SNR in each frequency bin
5. Returns weighted average across all segments

## Expected Results

For the ELAD-SVDSR dataset, typical SNR values are:

| Metric | Mean (dB) | Min (dB) | Max (dB) |
|--------|-----------|----------|----------|
| Basic SNR | 57.41 | 38.60 | 72.15 |
| SegSNR | 55.23 | 36.48 | 70.82 |
| fwSNR | 56.67 | 37.91 | 71.34 |

These values indicate studio-grade audio quality suitable for deepfake generation and detection research.

## Quality Thresholds

According to established literature:
- **High-precision voice analysis**: SNR ≥ 42 dB (Deliyski et al., 2005)
- **General speech applications**: SNR ≥ 30 dB
- **Professional studio standards**: Noise floor 20-30 dBA (typical), <15 dBA (high-end)

## Citation

If you use these tools or the ELAD-SVDSR dataset in your research, please cite:

```bibtex
@article{elad-svdsr2025,
  title={Extended-Length Audio Dataset for Synthetic Voice Detection and Speaker Recognition (ELAD-SVDSR)},
  author={[Authors]},
  journal={IEEE Data Descriptions},
  year={2025}
}
```

## References

- Deliyski, D. D., Shaw, H. S., & Evans, M. K. (2005). Adverse effects of environmental noise on acoustic voice quality measurements. *Journal of Voice*, 19(1), 15-28.
- International Electrotechnical Commission. (2013). *Electroacoustics--Sound level meters--Part 1: Specifications* (IEC 61672-1:2013).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or issues, please open an issue on GitHub or contact [your contact information].

## Acknowledgments

This work is part of the ELAD-SVDSR dataset project for synthetic voice detection and speaker recognition research.
