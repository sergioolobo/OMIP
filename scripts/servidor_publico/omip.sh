#!/usr/bin/env bash
# A corrida das 19:00 no servidor (omip-publico.timer): traz o código do repositório, junta as sessões do OMIP que faltem
# num contentor e publica omip/pub. Instalado em /opt/dashboard-trading, ao lado da das 10:00 (correr.sh), com a mesma
# cópia do repositório, o mesmo trinco e a mesma palavra-passe. O contentor só vê o código, a base cifrada do trading
# (para conferir a palavra-passe) e a pasta onde escreve.
set -euo pipefail
base="${BASE:-/opt/dashboard-trading}"
repo="$base/repo"
exec 9>"$base/.trinco"
flock -w 900 9 || { echo "::error::a outra corrida não acabou em 15 minutos"; exit 1; }

cd "$repo"
git fetch --quiet origin main
git reset --quiet --hard origin/main                # um envio que falhou refaz-se dos dados, não do commit
mkdir -p omip/pub
git clean -fdq -- omip/pub

TRADING_PALAVRA_PASSE="$(cat "$CREDENTIALS_DIRECTORY/palavra")"
export TRADING_PALAVRA_PASSE
codigo=0
docker run --rm --init --cap-drop ALL --security-opt no-new-privileges --memory 800m --cpus 1 --pids-limit 128 \
  -e TRADING_PALAVRA_PASSE \
  -v "$repo/scripts:/painel/scripts:ro" -v "$repo/trading/pub:/painel/trading/pub:ro" -v "$repo/omip/pub:/painel/omip/pub" \
  omip-publico:1 python scripts/omip_publico.py --atualizar || codigo=$?
unset TRADING_PALAVRA_PASSE
"$base/enviar.sh" main omip/pub "Cotações do OMIP"  # as sessões boas antes de uma que não se leu publicam-se na mesma
exit "$codigo"
