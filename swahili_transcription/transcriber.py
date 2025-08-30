"""Swahili audio transcription using OpenAI Whisper."""

import os
import logging
from pathlib import Path
from typing import Dict, Any, Union, Optional

import whisper
import torch

from .config import TranscriptionConfig


class SwahiliTranscriber:
    """Swahili audio transcriber using OpenAI Whisper with CUDA support."""
    
    def __init__(self, config: Optional[TranscriptionConfig] = None):
        """Initialize the transcriber with configuration.
        
        Args:
            config: Transcription configuration. If None, uses default config.
        """
        self.config = config or TranscriptionConfig()
        self.model = None
        self._setup_logging()
        
    def _setup_logging(self):
        """Setup logging configuration."""
        level = logging.INFO if self.config.verbose else logging.WARNING
        logging.basicConfig(
            level=level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
    def load_model(self):
        """Load the Whisper model with CUDA support if available."""
        if self.model is not None:
            return
            
        self.logger.info(f"Loading Whisper model '{self.config.model_size}' on device '{self.config.device}'")
        
        try:
            self.model = whisper.load_model(
                self.config.model_size,
                device=self.config.device
            )
            
            if self.config.device == "cuda":
                self.logger.info(f"CUDA device: {torch.cuda.get_device_name()}")
                self.logger.info(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
                
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
            
    def transcribe_audio(self, audio_path: Union[str, Path]) -> Dict[str, Any]:
        """Transcribe audio file to text.
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            Dictionary containing transcription results
            
        Raises:
            FileNotFoundError: If audio file doesn't exist
            RuntimeError: If transcription fails
        """
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
            
        if self.model is None:
            self.load_model()
            
        self.logger.info(f"Transcribing: {audio_path}")
        
        try:
            # Prepare transcription options
            options = {
                "language": self.config.language,
                "task": self.config.task,
                "fp16": self.config.fp16,
                "temperature": self.config.temperature,
                "compression_ratio_threshold": self.config.compression_ratio_threshold,
                "logprob_threshold": self.config.logprob_threshold,
                "no_speech_threshold": self.config.no_speech_threshold,
                "condition_on_previous_text": self.config.condition_on_previous_text,
                "suppress_tokens": self.config.suppress_tokens,
            }
            
            # Add optional parameters if specified
            if self.config.beam_size is not None:
                options["beam_size"] = self.config.beam_size
            if self.config.best_of is not None:
                options["best_of"] = self.config.best_of
            if self.config.patience is not None:
                options["patience"] = self.config.patience
            if self.config.length_penalty is not None:
                options["length_penalty"] = self.config.length_penalty
            if self.config.initial_prompt is not None:
                options["initial_prompt"] = self.config.initial_prompt
                
            # Perform transcription
            result = self.model.transcribe(str(audio_path), **options)
            
            self.logger.info("Transcription completed successfully")
            return result
            
        except Exception as e:
            self.logger.error(f"Transcription failed: {e}")
            raise RuntimeError(f"Transcription failed: {e}")
            
    def transcribe_to_file(self, audio_path: Union[str, Path], 
                          output_path: Optional[Union[str, Path]] = None) -> Path:
        """Transcribe audio and save to text file.
        
        Args:
            audio_path: Path to the audio file
            output_path: Path for output text file. If None, uses audio filename with .txt extension
            
        Returns:
            Path to the output text file
        """
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = audio_path.with_suffix('.txt')
        else:
            output_path = Path(output_path)
            
        result = self.transcribe_audio(audio_path)
        
        # Write transcription to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(result['text'])
            
        self.logger.info(f"Transcription saved to: {output_path}")
        return output_path
        
    def get_device_info(self) -> Dict[str, Any]:
        """Get information about the current device and CUDA availability.
        
        Returns:
            Dictionary containing device information
        """
        info = {
            "device": self.config.device,
            "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__,
        }
        
        if torch.cuda.is_available():
            info.update({
                "cuda_version": torch.version.cuda,
                "cuda_device_count": torch.cuda.device_count(),
                "cuda_device_name": torch.cuda.get_device_name(),
                "cuda_memory_total": torch.cuda.get_device_properties(0).total_memory,
                "cuda_memory_free": torch.cuda.mem_get_info()[0],
                "cuda_memory_used": torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0],
            })
            
        return info