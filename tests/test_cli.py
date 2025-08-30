"""Tests for CLI module."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import tempfile
from click.testing import CliRunner

from swahili_transcription.cli import main, batch


class TestCLI:
    """Test cases for CLI interface."""
    
    def setup_method(self):
        """Setup for each test method."""
        self.runner = CliRunner()
        
    def test_main_help(self):
        """Test CLI help output."""
        result = self.runner.invoke(main, ['--help'])
        assert result.exit_code == 0
        assert "Transcribe Swahili audio files" in result.output
        assert "AUDIO_PATH" in result.output
        
    def test_batch_help(self):
        """Test batch CLI help output."""
        result = self.runner.invoke(batch, ['--help'])
        assert result.exit_code == 0
        assert "Batch transcribe all audio files" in result.output
        assert "DIRECTORY" in result.output
        
    @patch('swahili_transcription.cli.SwahiliTranscriber')
    def test_info_flag(self, mock_transcriber_class):
        """Test --info flag shows device information."""
        # Setup mock
        mock_transcriber = Mock()
        mock_device_info = {
            'device': 'cuda',
            'cuda_available': True,
            'torch_version': '2.0.0',
            'cuda_version': '11.8',
            'cuda_device_count': 1,
            'cuda_device_name': 'NVIDIA RTX 3080',
            'cuda_memory_total': 10_000_000_000,
            'cuda_memory_free': 8_000_000_000,
        }
        mock_transcriber.get_device_info.return_value = mock_device_info
        mock_transcriber_class.return_value = mock_transcriber
        
        # Create temporary audio file
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_file:
            result = self.runner.invoke(main, [tmp_file.name, '--info'])
            
        assert result.exit_code == 0
        assert "Device Information:" in result.output
        assert "Device: cuda" in result.output
        assert "CUDA Available: True" in result.output
        assert "PyTorch Version: 2.0.0" in result.output
        assert "CUDA Version: 11.8" in result.output
        assert "CUDA Device Name: NVIDIA RTX 3080" in result.output
        
    @patch('swahili_transcription.cli.SwahiliTranscriber')
    def test_basic_transcription(self, mock_transcriber_class):
        """Test basic transcription command."""
        # Setup mock
        mock_transcriber = Mock()
        mock_transcriber.transcribe_to_file.return_value = Path("audio.txt")
        mock_transcriber_class.return_value = mock_transcriber
        
        # Create temporary files
        with tempfile.NamedTemporaryFile(suffix=".wav") as audio_file:
            with tempfile.NamedTemporaryFile(suffix=".txt", mode='w', delete=False) as text_file:
                text_file.write("Hujambo, habari za asubuhi?")
                text_path = Path(text_file.name)
                
            try:
                mock_transcriber.transcribe_to_file.return_value = text_path
                result = self.runner.invoke(main, [audio_file.name])
                
                assert result.exit_code == 0
                assert "Transcribing:" in result.output
                assert "✅ Transcription completed!" in result.output
                assert "Output saved to:" in result.output
                assert "Preview:" in result.output
                assert "Hujambo" in result.output
                
            finally:
                text_path.unlink()
                
    @patch('swahili_transcription.cli.SwahiliTranscriber')
    def test_transcription_with_options(self, mock_transcriber_class):
        """Test transcription with various CLI options."""
        # Setup mock
        mock_transcriber = Mock()
        mock_transcriber.transcribe_to_file.return_value = Path("output.txt")
        mock_transcriber_class.return_value = mock_transcriber
        
        with tempfile.NamedTemporaryFile(suffix=".wav") as audio_file:
            with tempfile.NamedTemporaryFile(suffix=".txt") as output_file:
                result = self.runner.invoke(main, [
                    audio_file.name,
                    '-o', output_file.name,
                    '-m', 'large',
                    '-d', 'cuda',
                    '-l', 'sw',
                    '-t', 'transcribe',
                    '-v',
                    '--temperature', '0.5',
                    '--beam-size', '3',
                    '--initial-prompt', 'Swahili audio'
                ])
                
        # Verify the transcriber was created with correct config
        mock_transcriber_class.assert_called_once()
        config = mock_transcriber_class.call_args[0][0]
        
        assert config.model_size == 'large'
        assert config.device == 'cuda'
        assert config.language == 'sw'
        assert config.task == 'transcribe'
        assert config.verbose is True
        assert config.temperature == 0.5
        assert config.beam_size == 3
        assert config.initial_prompt == 'Swahili audio'
        
    @patch('swahili_transcription.cli.SwahiliTranscriber')
    def test_transcription_error(self, mock_transcriber_class):
        """Test transcription error handling."""
        # Setup mock to raise exception
        mock_transcriber = Mock()
        mock_transcriber.transcribe_to_file.side_effect = Exception("Transcription failed")
        mock_transcriber_class.return_value = mock_transcriber
        
        with tempfile.NamedTemporaryFile(suffix=".wav") as audio_file:
            result = self.runner.invoke(main, [audio_file.name])
            
        assert result.exit_code == 1
        assert "❌ Error: Transcription failed" in result.output
        
    def test_nonexistent_file(self):
        """Test with nonexistent audio file."""
        result = self.runner.invoke(main, ['nonexistent.wav'])
        assert result.exit_code == 2  # Click's file not found exit code
        
    @patch('swahili_transcription.cli.SwahiliTranscriber')
    def test_batch_processing(self, mock_transcriber_class):
        """Test batch processing functionality."""
        # Setup mock
        mock_transcriber = Mock()
        mock_transcriber.transcribe_to_file.return_value = Path("output.txt")
        mock_transcriber_class.return_value = mock_transcriber
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create test audio files
            audio_files = []
            for i in range(3):
                audio_file = temp_path / f"audio{i}.wav"
                audio_file.touch()
                audio_files.append(audio_file)
                
            result = self.runner.invoke(batch, [str(temp_path)])
            
            assert result.exit_code == 0
            assert "Found 3 audio files to transcribe" in result.output
            assert "Batch transcription completed: 3/3 files processed successfully" in result.output
            
            # Verify transcriber was called for each file
            assert mock_transcriber.transcribe_to_file.call_count == 3
            
    @patch('swahili_transcription.cli.SwahiliTranscriber')
    def test_batch_processing_with_options(self, mock_transcriber_class):
        """Test batch processing with custom options."""
        # Setup mock
        mock_transcriber = Mock()
        mock_transcriber.transcribe_to_file.return_value = Path("output.txt")
        mock_transcriber_class.return_value = mock_transcriber
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create test audio files with different extensions
            (temp_path / "audio1.wav").touch()
            (temp_path / "audio2.mp3").touch()
            (temp_path / "audio3.flac").touch()
            (temp_path / "ignore.txt").touch()  # Should be ignored
            
            result = self.runner.invoke(batch, [
                str(temp_path),
                '-m', 'large',
                '-d', 'cuda',
                '-v',
                '--extensions', 'wav,mp3,flac'
            ])
            
            assert result.exit_code == 0
            assert "Found 3 audio files to transcribe" in result.output
            
            # Verify config
            config = mock_transcriber_class.call_args[0][0]
            assert config.model_size == 'large'
            assert config.device == 'cuda'
            assert config.verbose is True
            
    def test_batch_no_audio_files(self):
        """Test batch processing with no audio files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            (temp_path / "document.txt").touch()  # Non-audio file
            
            result = self.runner.invoke(batch, [str(temp_dir)])
            
            assert result.exit_code == 0
            assert "No audio files found" in result.output
            
    @patch('swahili_transcription.cli.SwahiliTranscriber')
    def test_batch_processing_with_errors(self, mock_transcriber_class):
        """Test batch processing with some transcription errors."""
        # Setup mock to fail on second file
        mock_transcriber = Mock()
        
        def transcribe_side_effect(audio_path):
            if "audio1" in str(audio_path):
                return Path("output1.txt")
            else:
                raise Exception("Transcription failed")
                
        mock_transcriber.transcribe_to_file.side_effect = transcribe_side_effect
        mock_transcriber_class.return_value = mock_transcriber
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create test audio files
            (temp_path / "audio0.wav").touch()
            (temp_path / "audio1.wav").touch()
            (temp_path / "audio2.wav").touch()
            
            result = self.runner.invoke(batch, [str(temp_path)])
            
            assert result.exit_code == 0
            assert "Found 3 audio files to transcribe" in result.output
            assert "Batch transcription completed: 1/3 files processed successfully" in result.output
            assert "✅ Success" in result.output
            assert "❌ Failed:" in result.output