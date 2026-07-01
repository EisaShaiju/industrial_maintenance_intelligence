# Use a lightweight Python base
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose port for Streamlit
EXPOSE 8501

# --- ADD THIS LINE ---
ENV PYTHONPATH="/app"

# Command to run the app
CMD ["streamlit", "run", "app/main.py"]