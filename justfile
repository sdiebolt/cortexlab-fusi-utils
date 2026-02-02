# Print the help message.
@help:
    echo "Usage: just [RECIPE]\n"
    just --list

# Build documentation.
docs:
    uv run sphinx-build -j auto docs/ docs/_build/html

# Clean documentation build artifacts.
clean-docs:
    rm -rf docs/_build/
    rm -rf docs/api/generated/

# Run all tests.
test:
    uv run pytest tests/

# Run tests with verbose output.
test-verbose:
    uv run pytest tests/ -v


# Run all pre-commit hooks.
pre-commit:
    uv run prek run --all-files

# Aliases
alias d := docs
alias cd := clean-docs
alias t := test
alias tv := test-verbose
alias pc := pre-commit
