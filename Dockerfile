FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /mlp

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY mlp ./mlp
COPY app ./app
COPY tests ./tests
COPY visualizer ./visualizer
COPY data/data.csv ./data/data.csv
COPY Makefile ./

EXPOSE 8000

CMD ["python", "visualizer/server.py", "--host", "0.0.0.0", "--port", "8000"]
