"""Configuration settings for Swahili transcription."""

from dataclasses import dataclass
from typing import Optional, Literal


@dataclass
class TranscriptionConfig:
    """Configuration for Swahili audio transcription."""
    
    model_size: Literal["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"] = "base"
    device: Optional[str] = None
    language: str = "sw"
    task: Literal["transcribe", "translate"] = "transcribe"
    verbose: bool = False
    fp16: bool = True
    temperature: float = 0.0
    beam_size: Optional[int] = None
    best_of: Optional[int] = None
    patience: Optional[float] = None
    length_penalty: Optional[float] = None
    suppress_tokens: str = "-1"
    initial_prompt: Optional[str] = None
    condition_on_previous_text: bool = True
    compression_ratio_threshold: float = 2.4
    logprob_threshold: float = -1.0
    no_speech_threshold: float = 0.6
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if self.device == "cuda" and not torch.cuda.is_available():
            print("Warning: CUDA requested but not available. Falling back to CPU.")
            self.device = "cpu"
            
        if self.device == "cpu":
            self.fp16 = False