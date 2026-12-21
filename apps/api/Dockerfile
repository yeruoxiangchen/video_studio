ARG PYTHON_IMAGE=public.ecr.aws/docker/library/python:3.12-slim-bookworm
FROM ${PYTHON_IMAGE} AS native-media-build
ENV CMAKE_BUILD_PARALLEL_LEVEL=2 PIP_NO_CACHE_DIR=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ cmake pkg-config \
       libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
    && rm -rf /var/lib/apt/lists/*
COPY native/media /native-media
RUN pip wheel --no-deps --wheel-dir /native-wheels /native-media

FROM ${PYTHON_IMAGE}

ARG CAMCAT_PREBUILT_RUNTIME=false
ARG VIDEOSTUDIO_CHROME_LIBS=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/apps/api:/app

RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then sed -i "s|http://deb.debian.org|https://deb.debian.org|g" /etc/apt/sources.list.d/debian.sources; fi
RUN if [ "$CAMCAT_PREBUILT_RUNTIME" != "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends ffmpeg curl libgomp1 fonts-noto-cjk melt \
      && rm -rf /var/lib/apt/lists/*; \
    elif ! command -v melt >/dev/null; then \
      apt-get update \
      && apt-get install -y --no-install-recommends melt fonts-noto-cjk \
      && rm -rf /var/lib/apt/lists/*; \
    fi

RUN if [ "$VIDEOSTUDIO_CHROME_LIBS" = "true" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends libnss3 libnspr4 libatk-bridge2.0-0 \
        libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libxkbcommon0 \
        libasound2 libpango-1.0-0 libcairo2 libcups2 fonts-liberation \
      && rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /app
COPY --from=native-media-build /native-wheels /native-wheels
RUN pip install --no-deps /native-wheels/*.whl && rm -rf /native-wheels
COPY pyproject.toml requirements.studio.txt requirements.planning.txt requirements.presentation.txt alembic.ini ./
ARG CAMCAT_INSTALL_DEV=false
ARG CAMCAT_INSTALL_TTS=false
RUN mkdir -p apps/api/camcat && touch apps/api/camcat/__init__.py
RUN if [ "$CAMCAT_PREBUILT_RUNTIME" = "true" ]; then \
      echo "Using prebuilt local dependency runtime"; \
    elif [ "$CAMCAT_INSTALL_DEV" = "true" ]; then \
      pip install -c requirements.studio.txt --timeout 120 --retries 8 '.[dev]'; \
    else \
      pip install -c requirements.studio.txt --timeout 120 --retries 8 .; \
    fi
RUN if [ "$CAMCAT_INSTALL_TTS" = "true" ]; then \
      pip install -c requirements.studio.txt --timeout 120 --retries 8 'piper-tts==1.3.0'; \
    fi
RUN pip install --no-deps --timeout 120 --retries 2 -r requirements.planning.txt
RUN pip install --no-deps --timeout 120 --retries 2 -r requirements.presentation.txt
RUN pip install -c requirements.studio.txt --timeout 120 --retries 2 "mcp==1.30.0" "shotcut-mcp==0.2.1" "pydantic-monty==1.7.0" "opentimelineio==0.18.1"
COPY apps/api ./apps/api
COPY tests ./tests
COPY scripts ./scripts
COPY services ./services
COPY packages/contracts ./packages/contracts
COPY apps/web/src/generated ./apps/web/src/generated
COPY docs ./docs
COPY infra/fonts/99-camcat-cjk.conf /etc/fonts/conf.d/99-camcat-cjk.conf
# PYTHONPATH loads the copied source; dependencies were installed in the cached layer above.

EXPOSE 8000
CMD ["uvicorn", "camcat.main:app", "--host", "0.0.0.0", "--port", "8000"]
