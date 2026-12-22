# O contentor onde corre o scripts/trading_publico.py no servidor: Python e o Chromium do Playwright, mais nada.
FROM python:3.13-slim-bookworm
ENV PLAYWRIGHT_BROWSERS_PATH=/navegador TRADING_BROWSER=chromium PYTHONUTF8=1 PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 TZ=Europe/Lisbon
RUN pip install --no-cache-dir --root-user-action=ignore playwright==1.62.0 openpyxl==3.1.5 cryptography==50.0.2 tzdata \
 && playwright install --with-deps --no-shell chromium \
 && rm -rf /var/lib/apt/lists/*
RUN useradd --uid 1000 --create-home robo
USER robo
WORKDIR /painel
