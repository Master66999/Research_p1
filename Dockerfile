FROM python:3.10-slim

WORKDIR /app

# Install system dependencies needed for compiling packages like psycopg2, lightgbm, xgboost, shap
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libpq-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Create directory for model storage
RUN mkdir -p models/saved

# Expose port
EXPOSE 8000

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Command to run API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
