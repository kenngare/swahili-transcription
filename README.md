# Swahili Audio Transcription

A Python tool for transcribing Swahili audio files to text using OpenAI's Whisper model with CUDA acceleration support.

## Features

- 🎯 **Optimized for Swahili**: Pre-configured for Swahili language transcription
- 🚀 **CUDA Support**: Automatic GPU acceleration when available
- 🔧 **Flexible Configuration**: Multiple model sizes and customization options
- 📁 **Batch Processing**: Transcribe multiple files at once
- 🖥️ **CLI Interface**: Easy-to-use command-line interface
- 📝 **Multiple Output Formats**: Text files with automatic naming
- 🔍 **Device Information**: Check CUDA availability and device specs

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, for acceleration)
- FFmpeg (for audio processing)

### Install FFmpeg

#### Ubuntu/Debian
```bash
sudo apt update
sudo apt install ffmpeg
```

#### macOS
```bash
brew install ffmpeg
```

#### Windows
Download from [FFmpeg official website](https://ffmpeg.org/download.html) or use chocolatey:
```bash
choco install ffmpeg
```

### Install the Package

1. Clone the repository:
```bash
git clone <repository-url>
cd swahili-transcription
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install the package in development mode:
```bash
pip install -e .
```

### CUDA Setup (Optional)

For GPU acceleration, ensure you have:
- CUDA Toolkit installed
- Compatible PyTorch with CUDA support

Install PyTorch with CUDA:
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Usage

### Command Line Interface

#### Basic Transcription

```bash
swahili-transcribe audio.wav
```

This will create `audio.txt` with the transcription.

#### Specify Output File

```bash
swahili-transcribe audio.wav -o transcription.txt
```

#### Use Different Model Size

```bash
swahili-transcribe audio.wav -m large
```

Available models: `tiny`, `base`, `small`, `medium`, `large`, `large-v2`, `large-v3`

#### Force CPU Usage

```bash
swahili-transcribe audio.wav -d cpu
```

#### Verbose Output

```bash
swahili-transcribe audio.wav -v
```

#### Advanced Options

```bash
swahili-transcribe audio.wav \
  --model large \
  --device cuda \
  --temperature 0.1 \
  --beam-size 5 \
  --initial-prompt "Hii ni mazungumzo ya kiswahili"
```

#### Batch Processing

Transcribe all audio files in a directory:

```bash
swahili-transcribe batch /path/to/audio/files
```

With custom options:
```bash
swahili-transcribe batch /path/to/audio/files -m large -v --extensions wav,mp3,m4a
```

#### Check Device Information

```bash
swahili-transcribe --info audio.wav
```

### Python API

#### Basic Usage

```python
from swahili_transcription import SwahiliTranscriber, TranscriptionConfig

# Use default configuration
transcriber = SwahiliTranscriber()

# Transcribe audio file
result = transcriber.transcribe_audio("audio.wav")
print(result['text'])

# Save to file
transcriber.transcribe_to_file("audio.wav", "output.txt")
```

#### Custom Configuration

```python
from swahili_transcription import SwahiliTranscriber, TranscriptionConfig

# Custom configuration
config = TranscriptionConfig(
    model_size="large",
    device="cuda",
    language="sw",
    temperature=0.1,
    beam_size=5,
    initial_prompt="Mazungumzo ya kiswahili"
)

transcriber = SwahiliTranscriber(config)
result = transcriber.transcribe_audio("audio.wav")
```

#### Device Information

```python
transcriber = SwahiliTranscriber()
device_info = transcriber.get_device_info()
print(f"Using device: {device_info['device']}")
print(f"CUDA available: {device_info['cuda_available']}")
```

## Configuration Options

### Model Sizes

| Model | Parameters | VRAM | Speed | Accuracy |
|-------|------------|------|-------|----------|
| tiny | 39M | ~1GB | ~32x | Good |
| base | 74M | ~1GB | ~16x | Better |
| small | 244M | ~2GB | ~6x | Good |
| medium | 769M | ~5GB | ~2x | Very Good |
| large | 1550M | ~10GB | 1x | Best |
| large-v2 | 1550M | ~10GB | 1x | Best |
| large-v3 | 1550M | ~10GB | 1x | Best |

### Advanced Parameters

- `temperature`: Controls randomness (0.0 = deterministic, higher = more random)
- `beam_size`: Number of beams for beam search (higher = better quality, slower)
- `initial_prompt`: Text to condition the model (useful for context)
- `fp16`: Use half precision (automatic on GPU, disabled on CPU)
- `compression_ratio_threshold`: Skip segments with high compression ratio
- `logprob_threshold`: Skip segments with low average log probability
- `no_speech_threshold`: Skip segments with high no-speech probability

## Supported Audio Formats

- WAV (.wav)
- MP3 (.mp3)
- M4A (.m4a)
- FLAC (.flac)
- OGG (.ogg)

And many more formats supported by FFmpeg.

## Performance Tips

1. **Use GPU**: CUDA acceleration provides significant speed improvements
2. **Choose appropriate model**: Balance between speed and accuracy based on your needs
3. **Batch processing**: More efficient for multiple files
4. **Audio quality**: Higher quality audio generally produces better transcriptions
5. **Memory management**: Larger models require more VRAM

## Troubleshooting

### CUDA Issues

```bash
# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Check device info
swahili-transcribe --info sample.wav
```

### Memory Issues

- Try a smaller model (`tiny`, `base`, `small`)
- Use CPU instead of GPU: `--device cpu`
- Process files individually instead of batch mode

### Audio Format Issues

- Install FFmpeg properly
- Convert audio to supported format:
```bash
ffmpeg -i input.m4v -acodec pcm_s16le -ar 16000 output.wav
```

### Poor Transcription Quality

- Try a larger model (`medium`, `large`, `large-v3`)
- Ensure good audio quality (clear speech, minimal noise)
- Use appropriate initial prompt for context
- Adjust temperature and beam size parameters

## Development

### Running Tests

```bash
pytest tests/
```

With coverage:
```bash
pytest tests/ --cov=swahili_transcription --cov-report=html
```

### Code Formatting

```bash
black swahili_transcription/
flake8 swahili_transcription/
```

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Run tests and ensure they pass
6. Submit a pull request

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for the excellent speech recognition model
- The Swahili language community for inspiring this specialized tool