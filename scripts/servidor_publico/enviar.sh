#!/usr/bin/env bash
# Commit e push de trading/publico, e só dessa pasta (trading_publico.py). O ramo pode andar entretanto (o
# computador da empresa e a tarefa do OMIP também publicam): junta-se o que lá estiver e tenta-se outra vez.
set -euo pipefail
ramo="${1:-main}"
git add -- trading/publico
if git diff --cached --quiet; then
  echo "::notice::Sem dados novos: nada para publicar."
  exit 0
fi
git commit --quiet -m "Dados públicos da REN para o trading ($(date -u +%Y-%m-%d)) [skip ci]"
for n in 1 2 3 4 5; do
  git pull --quiet --rebase origin "$ramo"
  if git push --quiet origin "HEAD:$ramo"; then
    echo "::notice::Publicado."
    exit 0
  fi
  sleep "$((n * ${ESPERA_ENVIO:-10}))"
done
echo "::error::não consegui publicar ao fim de 5 tentativas"
exit 1
