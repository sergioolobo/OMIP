#!/usr/bin/env bash
# A corrida diária no servidor (trading-publico.timer): traz o código do repositório, calcula os dias mais recentes
# num contentor e publica trading/publico. Instalado em /opt/dashboard-trading; não é o do repositório que corre, para
# que um commit não mude o que se executa fora do contentor.
set -euo pipefail
base="${BASE:-/opt/dashboard-trading}"
repo="$base/repo"
exec 9>"$base/.trinco"
flock -n 9 || { echo "Já há uma corrida a decorrer."; exit 0; }

cd "$repo"
git fetch --quiet origin main
git reset --quiet --hard origin/main                # um envio que falhou refaz-se dos dados, não do commit
mkdir -p trading/publico
git clean -fdq -- trading/publico

TRADING_PALAVRA_PASSE="$(cat "$CREDENTIALS_DIRECTORY/palavra")" REPO="$repo" "$base/contentor.sh" --gerar
"$base/enviar.sh" main
