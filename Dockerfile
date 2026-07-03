FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*


COPY . .


RUN pip3 install --upgrade pip

RUN pip3 install -r requirements.txt


EXPOSE 8000

CMD ["python3", "app.py"]