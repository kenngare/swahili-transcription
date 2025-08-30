.PHONY: install install-dev test test-cov lint format clean build upload help

# Default target
help:
	@echo "Available targets:"
	@echo "  install      - Install the package"
	@echo "  install-dev  - Install in development mode with dev dependencies"
	@echo "  test         - Run tests"
	@echo "  test-cov     - Run tests with coverage"
	@echo "  lint         - Run linting with flake8"
	@echo "  format       - Format code with black"
	@echo "  clean        - Clean build artifacts"
	@echo "  build        - Build the package"
	@echo "  upload       - Upload to PyPI (test)"
	@echo "  help         - Show this help message"

# Installation
install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

# Testing
test:
	pytest tests/

test-cov:
	pytest tests/ --cov=swahili_transcription --cov-report=term-missing --cov-report=html

# Code quality
lint:
	flake8 swahili_transcription/ tests/

format:
	black swahili_transcription/ tests/

# Cleanup
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -delete
	find . -type f -name "*.pyc" -delete

# Build and distribution
build: clean
	python -m build

upload: build
	python -m twine upload --repository testpypi dist/*

# CUDA setup helper
install-cuda:
	pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118

# Quick setup for development
setup-dev: install-dev
	@echo "Development environment ready!"
	@echo "Run 'make test' to verify installation"