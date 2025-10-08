# Contributing to jax-microbatch

We welcome contributions to jax-microbatch! This document provides guidelines for contributing to the project.

## Development Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/jax-microbatch.git
   cd jax-microbatch
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   make setup  # Or: pip install -e ".[dev]"
   ```

3. Install pre-commit hooks:
   ```bash
   pre-commit install
   ```

## Code Style

- We use [Ruff](https://github.com/astral-sh/ruff) for linting and formatting
- Code should pass `mypy` strict type checking
- Maximum line length is 100 characters
- Follow the existing code style in the project

## Testing

Run tests with:
```bash
make test  # Or: pytest tests/
```

Run all checks (lint + tests):
```bash
make all
```

## Submitting Changes

1. Fork the repository
2. Create a feature branch (`git checkout -b feature-name`)
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass and code passes linting
6. Commit your changes with descriptive commit messages
7. Push to your fork and submit a pull request

## Pull Request Guidelines

- Provide a clear description of the changes
- Include any relevant issue numbers
- Ensure all CI checks pass
- Update documentation if needed
- Add tests for bug fixes and new features

## Reporting Issues

- Use GitHub Issues to report bugs or request features
- Provide minimal reproducible examples for bugs
- Include system information (JAX version, Python version, OS)

## License

By contributing to jax-microbatch, you agree that your contributions will be licensed under the MIT License.