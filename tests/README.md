# CloudGlide OLAP Test Suite

## Overview

Test suite with **97 tests** covering validation, execution, query processing, scheduling, scaling and end-to-end runs.

## Test Results: 97/97 Passing

Verified December 2026 with Python 3.12.13 and the pinned `requirements.txt`.

| Test File | Tests | Passing |
|-----------|-------|---------|
| `test_validation.py` | 27 | 27 |
| `test_execution_model.py` | 18 | 18 |
| `test_query_processing_model.py` | 17 | 17 |
| `test_scaling_model_fixed.py` | 13 | 13 |
| `test_scheduling_model_fixed.py` | 12 | 12 |
| `test_integration.py` | 10 | 10 |

## Quick Start

### Run All Tests
```bash
python -m pytest tests/ -v
```

### Run Specific Test Files
```bash
# Validation (100% passing)
python -m pytest tests/test_validation.py -v

# Execution Model (100% passing)
python -m pytest tests/test_execution_model.py -v

# Scheduling (100% passing)
python -m pytest tests/test_scheduling_model_fixed.py -v

# Scaling
python -m pytest tests/test_scaling_model_fixed.py -v

# Query Processing (100% passing)
python -m pytest tests/test_query_processing_model.py -v
```

## Test Coverage by Module

### ✅ validation.py (27 tests)
- CSV schema validation
- CSV data validation (negative values, NaN, type errors)
- Simulation configuration validation
- Scheduling configuration validation
- Scaling configuration validation
- Execution parameters validation

### ✅ execution_model.py (18 tests)
- State initialization for all 6 architectures
- Cost calculation and tracking
- Autoscaling hooks (DWaaS, Elastic Pool)
- Event processing (arrival events)
- Metrics collection and reporting
- Edge cases (missing files, zero hit rates)

### ✅ query_processing_model.py (17 tests)
- Memory tier assignment (DRAM/SSD/S3)
- Cache warmup progression
- I/O simulation (DWaaS, QaaS)
- CPU simulation with parallelization
- Core allocation algorithms
- Job finalization and estimators

### ✅ scheduling_model.py (12 tests)
- FCFS (First-Come-First-Served) scheduling
- SJF (Shortest Job First) scheduling
- LJF (Longest Job First) scheduling
- I/O and CPU scheduler integration
- Concurrency limit enforcement
- Edge cases (zero cores, large queues, zero delta time)

### ✅ scaling_model.py (13 tests)
- Queue-based autoscaling
- Reactive autoscaling
- Predictive autoscaling
- Elastic Pool VPU scaling
- Edge cases

### ✅ test_integration.py (10 tests)
- End-to-end simulation runs

## Test Fixtures

### Common Fixtures
```python
@pytest.fixture
def config():
    """Returns default SimulationConfig"""

@pytest.fixture
def sample_jobs():
    """Returns list of test Job objects"""

@pytest.fixture
def test_csv_file():
    """Creates temporary CSV file for testing"""
```

## Generating Coverage Reports

### HTML Coverage Report
```bash
python -m pytest tests/ --cov=cloudglide --cov-report=html
open htmlcov/index.html
```

### Terminal Coverage Report
```bash
python -m pytest tests/ --cov=cloudglide --cov-report=term-missing
```

## Writing New Tests

### Test Structure
```python
import pytest
from cloudglide.module import function_to_test

class TestFeatureName:
    """Test suite for specific feature."""

    def test_basic_functionality(self):
        """Test basic behavior."""
        result = function_to_test(params)
        assert result == expected

    def test_edge_case(self):
        """Test edge case handling."""
        with pytest.raises(ExpectedException):
            function_to_test(invalid_params)
```

### Best Practices
1. Use descriptive test names: `test_what_when_expected()`
2. One assertion per test when possible
3. Use fixtures for common setup
4. Test both success and failure paths
5. Include edge cases (empty, zero, negative, None)

## CI/CD Integration

### GitHub Actions Example
```yaml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
        with:
          python-version: '3.10'
      - run: pip install -r requirements.txt pytest-cov
      - run: pytest tests/ --cov=cloudglide --cov-report=xml
      - uses: codecov/codecov-action@v2
```

## Troubleshooting

### Import Errors
```bash
# Ensure cloudglide is in Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### Test Collection Errors
```bash
# Check for syntax errors
python -m pytest --collect-only tests/
```

### Slow Tests
```bash
# Run tests in parallel (requires pytest-xdist)
pip install pytest-xdist
pytest tests/ -n auto
```

## Questions or Issues?

Contact: geom@in.tum.de
