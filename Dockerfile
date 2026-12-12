FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
ENV MPLBACKEND=Agg
VOLUME ["/app/output"]
CMD ["python", "portfolio_manager.py"]
