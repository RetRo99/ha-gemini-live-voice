ARG BUILD_FROM=ghcr.io/home-assistant/amd64-base-debian:bookworm
FROM ${BUILD_FROM}
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /app/
RUN pip3 install -r /app/requirements.txt
# Voice fingerprint model (3D-Speaker CAM++, VoxCeleb, ~28 MB), pinned by SHA-256
RUN python3 -c "import urllib.request as u, hashlib; d = u.urlopen('https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx').read(); assert hashlib.sha256(d).hexdigest() == '98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5'; open('/app/voice_model.onnx', 'wb').write(d)"
COPY app.py speaker_id.py /app/
CMD ["python3", "/app/app.py"]
