#!/bin/bash
# Doble clic para arrancar. Cierra esta ventana para pararlo.
cd "$(dirname "$0")" || exit 1
echo "Vigilando BTC y ETH cada 5 minutos con dinero ficticio. El primer arranque tarda un minuto."
# caffeinate -s evita que el Mac se duerma solo mientras esta enchufado
exec caffeinate -s .venv/bin/python playbook/watch.py --loop
