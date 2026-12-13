# 예측 서버를 인터넷에 올릴 때 쓰는 설정. 방법은 docs/배포안내.md
FROM python:3.14-slim

# LightGBM이 쓰는 병렬 계산 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt

COPY clean.py features.py predictor.py server.py ./
COPY static static
COPY models/pitch_model.txt models/meta.json models/
COPY data/processed/pitches.parquet data/processed/

RUN useradd --no-create-home app
USER app
ENV PYTHONUNBUFFERED=1
CMD ["python", "server.py", "--host", "0.0.0.0"]
