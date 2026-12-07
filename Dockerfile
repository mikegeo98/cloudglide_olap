# Reproducible environment for the CloudGlide simulator and the paper figures.
#
#   docker build -t cloudglide .
#   docker run --rm cloudglide                                # run the test suite
#   docker run --rm -v "$PWD/out:/app/cloudglide/output_simulation" cloudglide \
#       python main.py tpch_all cloudglide/simulations/tpch.json --seed 42
FROM python:3.12.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "-m", "pytest", "tests", "-q"]
