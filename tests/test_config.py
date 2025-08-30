"""Tests for configuration module."""

import pytest
from unittest.mock import patch

from swahili_transcription.config import TranscriptionConfig


class TestTranscriptionConfig:
    """Test cases for TranscriptionConfig class."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = TranscriptionConfig()
        
        assert config.model_size == "base"
        assert config.language == "sw"
        assert config.task == "transcribe"
        assert config.verbose is False
        assert config.fp16 is True
        assert config.temperature == 0.0
        assert config.condition_on_previous_text is True
        
    def test_custom_config(self):
        """Test custom configuration values."""
        config = TranscriptionConfig(
            model_size="large",
            language="en",
            task="translate",
            verbose=True,
            temperature=0.5
        )
        
        assert config.model_size == "large"
        assert config.language == "en"
        assert config.task == "translate"
        assert config.verbose is True
        assert config.temperature == 0.5
        
    @patch('torch.cuda.is_available', return_value=True)
    def test_cuda_device_detection(self, mock_cuda):
        """Test CUDA device detection when available."""
        config = TranscriptionConfig()
        assert config.device == "cuda"
        assert config.fp16 is True
        
    @patch('torch.cuda.is_available', return_value=False)
    def test_cpu_fallback(self, mock_cuda):
        """Test CPU fallback when CUDA not available."""
        config = TranscriptionConfig()
        assert config.device == "cpu"
        assert config.fp16 is False
        
    @patch('torch.cuda.is_available', return_value=False)
    @patch('builtins.print')
    def test_cuda_requested_but_unavailable(self, mock_print, mock_cuda):
        """Test warning when CUDA requested but not available."""
        config = TranscriptionConfig(device="cuda")
        assert config.device == "cpu"
        assert config.fp16 is False
        mock_print.assert_called_with("Warning: CUDA requested but not available. Falling back to CPU.")
        
    def test_explicit_device_setting(self):
        """Test explicit device setting."""
        config = TranscriptionConfig(device="cpu")
        assert config.device == "cpu"
        assert config.fp16 is False
        
    def test_model_size_validation(self):
        """Test that valid model sizes work."""
        valid_sizes = ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"]
        
        for size in valid_sizes:
            config = TranscriptionConfig(model_size=size)
            assert config.model_size == size