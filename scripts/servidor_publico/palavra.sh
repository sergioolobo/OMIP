#!/usr/bin/env bash
# Guarda a palavra-passe do dashboard no servidor: confirma que há acesso de escrita ao repositório, pede a palavra-passe
# sem a mostrar, confirma que abre os dados publicados, cifra-a com a chave da máquina (systemd-creds) e faz logo a
# primeira corrida. Corre-se outra vez se a palavra-passe do dashboard mudar.
set -euo pipefail
base=/opt/dashboard-trading
destino=/etc/credstore.encrypted/trading-publico.palavra
[ "$(id -u)" = 0 ] || exec sudo "$0" "$@"

if ! runuser -u ubuntu -- git -C "$base/repo" push --quiet --dry-run origin HEAD:refs/heads/main; then
  echo "Este servidor ainda não consegue escrever no repositório. No GitHub, em Settings > Deploy keys > Add deploy key,"
  echo "cola esta chave e marca «Allow write access»:"
  cat "$base/chave/github.pub"
  exit 1
fi
read -rsp "Palavra-passe do dashboard: " TRADING_PALAVRA_PASSE; echo
export TRADING_PALAVRA_PASSE
echo "A confirmar..."
runuser -u ubuntu -- "$base/contentor.sh" --conferir-palavra
install -d -m 700 /etc/credstore.encrypted
printf %s "$TRADING_PALAVRA_PASSE" | systemd-creds encrypt --with-key=host --name=palavra - "$destino.novo" \
  2> >(grep -v "not located on encrypted media" >&2 || true)
unset TRADING_PALAVRA_PASSE
chmod 600 "$destino.novo"
mv "$destino.novo" "$destino"
echo "Guardada. A fazer a primeira corrida (uns três minutos)..."
if systemctl start trading-publico.service; then
  systemctl enable --quiet --now trading-publico.timer
  journalctl -u trading-publico.service -n 4 --no-pager -o cat
  echo "Feito. A partir de agora corre sozinho todos os dias às 10:00."
else
  echo "A corrida falhou:"
  journalctl -u trading-publico.service -n 15 --no-pager -o cat
  exit 1
fi
