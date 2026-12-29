FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY retina retina
COPY app app
COPY results results
RUN python -m retina.weights
EXPOSE 8000
# one worker: each worker would load its own copy of the model
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "120", "app.server:create_app()"]
