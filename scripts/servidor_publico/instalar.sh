#!/usr/bin/env bash
# Instala ou atualiza as corridas diárias (a das 10:00, da REN, e a das 19:00, do OMIP) num servidor Ubuntu com
# Docker, a partir desta pasta. A palavra-passe não é aqui:
# é com o palavra.sh, depois de a chave que isto mostra no fim estar no GitHub.
set -euo pipefail
aqui="$(cd "$(dirname "$0")" && pwd)"
base=/opt/dashboard-trading
git_leitura=https://github.com/sergioolobo/OMIP.git
git_escrita=git@github.com:sergioolobo/OMIP.git

sudo install -d -o ubuntu -g ubuntu -m 755 "$base"
install -d -m 700 "$base/chave"
install -m 755 "$aqui"/{correr,contentor,enviar,palavra,omip}.sh "$base/"
docker image inspect trading-publico:1 >/dev/null 2>&1 || docker build -t trading-publico:1 "$aqui"
docker image inspect omip-publico:1 >/dev/null 2>&1 || docker build -t omip-publico:1 -f "$aqui/Dockerfile.omip" "$aqui"
[ -f "$base/chave/github" ] || ssh-keygen -q -t ed25519 -N "" -C "dashboard-trading (dados publicos da REN)" -f "$base/chave/github"
# as chaves do GitHub, da página oficial dele por https: não se aceita a primeira que aparecer
curl -fsS https://api.github.com/meta | python3 -c \
  "import json, sys; print('\n'.join('github.com ' + k for k in json.load(sys.stdin)['ssh_keys']))" > "$base/chave/known_hosts"
if [ ! -d "$base/repo" ]; then
  git clone --quiet --depth 1 --filter=blob:none --sparse "$git_leitura" "$base/repo"
fi
git -C "$base/repo" sparse-checkout set scripts trading/pub trading/publico omip/pub
git -C "$base/repo" remote set-url --push origin "$git_escrita"
git -C "$base/repo" config user.name trading-publico
git -C "$base/repo" config user.email trading-publico@localhost
git -C "$base/repo" config core.sshCommand \
  "ssh -i $base/chave/github -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$base/chave/known_hosts"
sudo install -m 644 "$aqui"/{trading,omip}-publico.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload
echo "Instalado. A chave para o GitHub (Settings > Deploy keys, com «Allow write access»):"
cat "$base/chave/github.pub"
