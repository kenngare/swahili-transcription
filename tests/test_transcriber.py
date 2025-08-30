"""Tests for transcriber module."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import tempfile
import json

from swahili_transcription.transcriber import SwahiliTranscriber
from swahili_transcription.config import TranscriptionConfig


class TestSwahiliTranscriber:
    """Test cases for SwahiliTranscriber class."""
    
    def setup_method(self):
        """Setup for each test method."""
        self.config = TranscriptionConfig(device="cpu", verbose=False)
        self.transcriber = SwahiliTranscriber(self.config)
        
    def test_init_default_config(self):
        """Test initialization with default config."""
        transcriber = SwahiliTranscriber()
        assert transcriber.config is not None
        assert transcriber.model is None
        
    def test_init_custom_config(self):
        """Test initialization with custom config."""
        custom_config = TranscriptionConfig(model_size="large", verbose=True)
        transcriber = SwahiliTranscriber(custom_config)
        assert transcriber.config == custom_config
        assert transcriber.config.model_size == "large"
        assert transcriber.config.verbose is True
        
    @patch('whisper.load_model')
    @patch('torch.cuda.is_available', return_value=False)
    def test_load_model_cpu(self, mock_cuda, mock_whisper):
        """Test loading model on CPU."""
        mock_model = Mock()
        mock_whisper.return_value = mock_model
        
        self.transcriber.load_model()
        
        mock_whisper.assert_called_once_with("base", device="cpu")
        assert self.transcriber.model == mock_model
        
    @patch('whisper.load_model')
    @patch('torch.cuda.is_available', return_value=True)
    @patch('torch.cuda.get_device_name', return_value="NVIDIA RTX 3080")
    @patch('torch.cuda.get_device_properties')
    def test_load_model_cuda(self, mock_props, mock_device_name, mock_cuda, mock_whisper):
        """Test loading model on CUDA."""
        mock_model = Mock()
        mock_whisper.return_value = mock_model
        mock_props.return_value.total_memory = 10 * 1e9  # 10GB
        
        config = TranscriptionConfig(device="cuda")
        transcriber = SwahiliTranscriber(config)
        transcriber.load_model()
        
        mock_whisper.assert_called_once_with("base", device="cuda")
        assert transcriber.model == mock_model
        
    @patch('whisper.load_model')
    def test_load_model_failure(self, mock_whisper):
        """Test model loading failure."""
        mock_whisper.side_effect = Exception("Model loading failed")
        
        with pytest.raises(Exception, match="Model loading failed"):
            self.transcriber.load_model()
            
    def test_transcribe_audio_file_not_found(self):
        """Test transcription with non-existent file."""
        with pytest.raises(FileNotFoundError):
            self.transcriber.transcribe_audio("nonexistent.wav")
            
    @patch('whisper.load_model')
    def test_transcribe_audio_success(self, mock_whisper):
        """Test successful audio transcription."""
        # Setup mock model
        mock_model = Mock()
        mock_result = {
            "text": "Hujambo, habari za asubuhi?",
            "segments": [],
            "language": "sw"
        }
        mock_model.transcribe.return_value = mock_result
        mock_whisper.return_value = mock_model
        
        # Create temporary audio file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)
            
        try:
            result = self.transcriber.transcribe_audio(tmp_path)
            
            assert result == mock_result
            assert result["text"] == "Hujambo, habari za asubuhi?"
            assert result["language"] == "sw"
            
            # Verify model.transcribe was called with correct parameters
            mock_model.transcribe.assert_called_once()
            args, kwargs = mock_model.transcribe.call_args
            assert args[0] == str(tmp_path)
            assert kwargs["language"] == "sw"
            assert kwargs["task"] == "transcribe"
            
        finally:
            tmp_path.unlink()
            
    @patch('whisper.load_model')
    def test_transcribe_audio_with_options(self, mock_whisper):
        """Test transcription with custom options."""
        # Setup mock model
        mock_model = Mock()
        mock_result = {"text": "Test transcription", "segments": []}
        mock_model.transcribe.return_value = mock_result
        mock_whisper.return_value = mock_model
        
        # Custom config with options
        config = TranscriptionConfig(
            temperature=0.5,
            beam_size=3,
            initial_prompt="This is Swahili audio"
        )
        transcriber = SwahiliTranscriber(config)
        
        # Create temporary audio file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)
            
        try:
            transcriber.transcribe_audio(tmp_path)
            
            # Verify options were passed correctly
            args, kwargs = mock_model.transcribe.call_args
            assert kwargs["temperature"] == 0.5
            assert kwargs["beam_size"] == 3
            assert kwargs["initial_prompt"] == "This is Swahili audio"
            
        finally:
            tmp_path.unlink()
            
    @patch('whisper.load_model')
    def test_transcribe_to_file(self, mock_whisper):
        """Test transcription to file."""
        # Setup mock model
        mock_model = Mock()
        mock_result = {"text": "Hujambo, habari za asubuhi?"}
        mock_model.transcribe.return_value = mock_result
        mock_whisper.return_value = mock_model
        
        # Create temporary audio file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
            audio_path = Path(audio_file.name)
            
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as text_file:
            text_path = Path(text_file.name)
            
        try:
            result_path = self.transcriber.transcribe_to_file(audio_path, text_path)
            
            assert result_path == text_path
            
            # Check that text was written to file
            with open(text_path, 'r', encoding='utf-8') as f:
                content = f.read()
                assert content == "Hujambo, habari za asubuhi?"
                
        finally:
            audio_path.unlink()
            text_path.unlink()
            
    @patch('whisper.load_model')
    def test_transcribe_to_file_auto_name(self, mock_whisper):
        """Test transcription to file with automatic naming."""
        # Setup mock model
        mock_model = Mock()
        mock_result = {"text": "Test transcription"}
        mock_model.transcribe.return_value = mock_result
        mock_whisper.return_value = mock_model
        
        # Create temporary audio file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
            audio_path = Path(audio_file.name)
            expected_text_path = audio_path.with_suffix('.txt')
            
        try:
            result_path = self.transcriber.transcribe_to_file(audio_path)
            
            assert result_path == expected_text_path
            assert expected_text_path.exists()
            
            # Check content
            with open(expected_text_path, 'r', encoding='utf-8') as f:
                content = f.read()
                assert content == "Test transcription"
                
        finally:
            audio_path.unlink()
            if expected_text_path.exists():
                expected_text_path.unlink()
                
    @patch('torch.cuda.is_available', return_value=True)
    @patch('torch.version.cuda', "11.8")
    @patch('torch.cuda.device_count', return_value=1)
    @patch('torch.cuda.get_device_name', return_value="NVIDIA RTX 3080")
    @patch('torch.cuda.get_device_properties')
    @patch('torch.cuda.mem_get_info', return_value=(8_000_000_000, 10_000_000_000))
    def test_get_device_info_cuda(self, mock_mem_info, mock_props, mock_device_name, 
                                 mock_device_count, mock_cuda_version, mock_cuda_available):
        """Test device info with CUDA available."""
        mock_props.return_value.total_memory = 10_000_000_000
        
        config = TranscriptionConfig(device="cuda")
        transcriber = SwahiliTranscriber(config)
        
        device_info = transcriber.get_device_info()
        
        assert device_info["device"] == "cuda"
        assert device_info["cuda_available"] is True
        assert device_info["cuda_version"] == "11.8"
        assert device_info["cuda_device_count"] == 1
        assert device_info["cuda_device_name"] == "NVIDIA RTX 3080"
        assert device_info["cuda_memory_total"] == 10_000_000_000
        assert device_info["cuda_memory_free"] == 8_000_000_000
        assert device_info["cuda_memory_used"] == 2_000_000_000
        
    @patch('torch.cuda.is_available', return_value=False)
    def test_get_device_info_cpu(self, mock_cuda_available):
        """Test device info with CPU only."""
        device_info = self.transcriber.get_device_info()
        
        assert device_info["device"] == "cpu"
        assert device_info["cuda_available"] is False
        assert "cuda_version" not in device_info
        assert "cuda_device_count" not in device_info