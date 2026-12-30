# Built from the folder that scripts/make_space.py assembles.
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/demo

# CPU wheels only: the CUDA build is several gigabytes larger.
RUN pip install --no-cache-dir "torch>=2.5,<2.15" --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[app]"

COPY --chown=user app ./app
USER user
ENV PYTHONUNBUFFERED=1
EXPOSE 7860
HEALTHCHECK --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:7860/api/health', timeout=3)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
