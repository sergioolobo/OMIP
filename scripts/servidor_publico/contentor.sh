#!/usr/bin/env bash
# O trading_publico.py num contentor sem privilégios: só vê o código, o que está publicado (cifrado) e a pasta onde
# escreve. Não vê a base de dados nem as outras pastas do servidor. A palavra-passe passa pelo ambiente, sem se mostrar.
set -euo pipefail
repo="${REPO:-/opt/dashboard-trading/repo}"
mkdir -p "$repo/trading/publico"
exec docker run --rm --init --cap-drop ALL --security-opt no-new-privileges \
  --memory 1500m --cpus 1.5 --pids-limit 512 --shm-size 256m \
  -e TRADING_PALAVRA_PASSE \
  -v "$repo/scripts:/painel/scripts:ro" -v "$repo/trading/pub:/painel/trading/pub:ro" \
  -v "$repo/trading/publico:/painel/trading/publico" \
  trading-publico:1 python scripts/trading_publico.py "$@"
