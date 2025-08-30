"""Command-line interface for Swahili transcription."""

import sys
from pathlib import Path
from typing import Optional

import click

from .transcriber import SwahiliTranscriber
from .config import TranscriptionConfig


@click.command()
@click.argument('audio_path', type=click.Path(exists=True, path_type=Path))
@click.option('-o', '--output', type=click.Path(path_type=Path),
              help='Output text file path (default: same as input with .txt extension)')
@click.option('-m', '--model', 
              type=click.Choice(['tiny', 'base', 'small', 'medium', 'large', 'large-v2', 'large-v3']),
              default='base',
              help='Whisper model size (default: base)')
@click.option('-d', '--device', type=str,
              help='Device to use (cuda/cpu, default: auto-detect)')
@click.option('-l', '--language', default='sw',
              help='Language code (default: sw for Swahili)')
@click.option('-t', '--task', type=click.Choice(['transcribe', 'translate']), 
              default='transcribe',
              help='Task to perform (default: transcribe)')
@click.option('-v', '--verbose', is_flag=True,
              help='Enable verbose output')
@click.option('--no-fp16', is_flag=True,
              help='Disable fp16 precision (forced on CPU)')
@click.option('--temperature', type=float, default=0.0,
              help='Temperature for sampling (default: 0.0)')
@click.option('--beam-size', type=int,
              help='Beam size for beam search decoding')
@click.option('--initial-prompt', type=str,
              help='Initial prompt to condition the model')
@click.option('--info', is_flag=True,
              help='Show device information and exit')
def main(audio_path: Path, output: Optional[Path], model: str, device: Optional[str],
         language: str, task: str, verbose: bool, no_fp16: bool, temperature: float,
         beam_size: Optional[int], initial_prompt: Optional[str], info: bool):
    """Transcribe Swahili audio files using OpenAI Whisper.
    
    AUDIO_PATH: Path to the audio file to transcribe
    """
    
    # Create configuration
    config = TranscriptionConfig(
        model_size=model,
        device=device,
        language=language,
        task=task,
        verbose=verbose,
        fp16=not no_fp16,
        temperature=temperature,
        beam_size=beam_size,
        initial_prompt=initial_prompt,
    )
    
    # Initialize transcriber
    transcriber = SwahiliTranscriber(config)
    
    # Show device info if requested
    if info:
        device_info = transcriber.get_device_info()
        click.echo("Device Information:")
        click.echo(f"  Device: {device_info['device']}")
        click.echo(f"  CUDA Available: {device_info['cuda_available']}")
        click.echo(f"  PyTorch Version: {device_info['torch_version']}")
        
        if device_info['cuda_available']:
            click.echo(f"  CUDA Version: {device_info.get('cuda_version', 'N/A')}")
            click.echo(f"  CUDA Devices: {device_info.get('cuda_device_count', 0)}")
            click.echo(f"  CUDA Device Name: {device_info.get('cuda_device_name', 'N/A')}")
            click.echo(f"  CUDA Memory Total: {device_info.get('cuda_memory_total', 0) / 1e9:.1f} GB")
            click.echo(f"  CUDA Memory Free: {device_info.get('cuda_memory_free', 0) / 1e9:.1f} GB")
        
        return
    
    try:
        # Perform transcription
        click.echo(f"Transcribing: {audio_path}")
        click.echo(f"Model: {config.model_size}")
        click.echo(f"Device: {config.device}")
        click.echo(f"Language: {config.language}")
        
        output_path = transcriber.transcribe_to_file(audio_path, output)
        
        click.echo(f"✅ Transcription completed!")
        click.echo(f"Output saved to: {output_path}")
        
        # Show preview of transcription
        if output_path.exists():
            with open(output_path, 'r', encoding='utf-8') as f:
                text = f.read().strip()
                if text:
                    click.echo(f"\nPreview:")
                    preview = text[:200] + "..." if len(text) > 200 else text
                    click.echo(f"  {preview}")
                    
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@click.command()
@click.argument('directory', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('-m', '--model', 
              type=click.Choice(['tiny', 'base', 'small', 'medium', 'large', 'large-v2', 'large-v3']),
              default='base',
              help='Whisper model size (default: base)')
@click.option('-d', '--device', type=str,
              help='Device to use (cuda/cpu, default: auto-detect)')
@click.option('-v', '--verbose', is_flag=True,
              help='Enable verbose output')
@click.option('--extensions', default='wav,mp3,m4a,flac,ogg',
              help='Audio file extensions to process (comma-separated)')
def batch(directory: Path, model: str, device: Optional[str], verbose: bool, extensions: str):
    """Batch transcribe all audio files in a directory.
    
    DIRECTORY: Directory containing audio files to transcribe
    """
    
    # Parse extensions
    ext_list = [f".{ext.strip().lower()}" for ext in extensions.split(',')]
    
    # Find audio files
    audio_files = []
    for ext in ext_list:
        audio_files.extend(directory.glob(f"*{ext}"))
        
    if not audio_files:
        click.echo(f"No audio files found in {directory} with extensions: {extensions}")
        return
        
    click.echo(f"Found {len(audio_files)} audio files to transcribe")
    
    # Create configuration
    config = TranscriptionConfig(
        model_size=model,
        device=device,
        language='sw',
        verbose=verbose,
    )
    
    # Initialize transcriber
    transcriber = SwahiliTranscriber(config)
    
    # Process each file
    success_count = 0
    for i, audio_file in enumerate(audio_files, 1):
        try:
            click.echo(f"\n[{i}/{len(audio_files)}] Processing: {audio_file.name}")
            transcriber.transcribe_to_file(audio_file)
            success_count += 1
            click.echo("✅ Success")
        except Exception as e:
            click.echo(f"❌ Failed: {e}")
            
    click.echo(f"\nBatch transcription completed: {success_count}/{len(audio_files)} files processed successfully")


if __name__ == '__main__':
    main()