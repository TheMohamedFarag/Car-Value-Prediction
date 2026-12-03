# Car Value Prediction - follows the lecture's Dockerfile (Session 8, "Docker").
#   docker build -t car-value-app .
#   docker run --rm -p 5000:5000 car-value-app
#
# Differences from the slide, needed for it to build today:
#   * ubuntu:24.04 instead of ubuntu:latest, so the pinned package versions exist
#   * packages go into a virtual environment (Ubuntu now refuses system-wide pip)
FROM ubuntu:24.04

RUN apt-get update \
  && apt-get upgrade -y \
  && apt-get install -y python3-pip python3-dev python3-venv libgomp1 \
  && python3 -m venv /venv \
  && /venv/bin/pip install --upgrade pip

ENV PATH="/venv/bin:$PATH" \
    CVP_API_HOST=0.0.0.0 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /app

COPY requirements.txt requirements.txt

RUN pip install --requirement requirements.txt

ADD src src
ADD tests tests
ADD run_app.py run_app.py
ADD run.py run.py
# extra for this project: the Streamlit dashboard and what it displays
ADD streamlit_app.py streamlit_app.py
ADD reports reports
ADD artifacts/metrics artifacts/metrics
# the data split is only needed by the tests, and removed after them
ADD artifacts/splits artifacts/splits

# run tests
RUN sed -i 's/\r$//' tests/test_all.sh \
  && chmod +x tests/test_all.sh \
  && tests/test_all.sh \
  && rm -r tests artifacts/splits

EXPOSE 5000 8501
CMD ["python3", "-u", "run_app.py"]
