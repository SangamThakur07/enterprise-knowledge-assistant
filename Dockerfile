# Start from a lightweight official Python image - "slim" has just enough
# to run Python, without the bloat of a full OS. Using the exact version
# your project was built with avoids "works on my machine" surprises.
FROM python:3.11-slim

# All following commands run from this directory INSIDE the container
WORKDIR /app

# Copy requirements FIRST, before the rest of the code. This is a
# deliberate ordering trick: Docker caches each step, so if you change
# your code but NOT requirements.txt, Docker skips reinstalling all
# dependencies on your next build - much faster iteration.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the rest of the project (code + docs folder)
COPY . .

# Documents this container listens on port 8000 (informational - doesn't
# actually open the port, that happens in docker-compose.yml)
EXPOSE 8000

# The command that runs when the container starts.
# --host 0.0.0.0 is REQUIRED (not optional) - it means "accept connections
# from outside this container", not just from localhost inside it.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
