# ── Base ───────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# ── Dependencies ───────────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Source ─────────────────────────────────────────────────────────────────────
COPY . .

# Create runtime directories (populated at train time or mounted as volumes)
RUN mkdir -p data models logs mlruns

# ── Expose & run ───────────────────────────────────────────────────────────────
EXPOSE 5000
CMD ["python", "api/app.py"]
