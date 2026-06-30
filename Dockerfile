# Base image
FROM python:3.11-slim

# For cleaning LOGS 
ENV PREFECT_SERVER_ANALYTICS_ENABLED=false
# Working directory
WORKDIR /app

# Dependencies install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


COPY . .

CMD ["python", "pipeline.py"]