"""Swahili audio transcription using OpenAI Whisper with CUDA support."""

__version__ = "1.0.0"
__author__ = "Swahili Transcription Team"

from .transcriber import SwahiliTranscriber
from .config import TranscriptionConfig

__all__ = ["SwahiliTranscriber", "TranscriptionConfig"]