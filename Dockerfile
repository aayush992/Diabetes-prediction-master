FROM python:3.11-slim

WORKDIR /app

# Do not generate .pyc files
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=5000

# Install dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

EXPOSE 5000

# Use gunicorn as the production server
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:5000", "--workers", "2"]
