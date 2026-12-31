#!/bin/bash
# El vigilante con el bot encendido: envía las señales a la red de PRUEBAS de Hyperliquid, con dinero ficticio.
cd "$(dirname "$0")" || exit 1
if [ ! -f playbook/live/bot.json ]; then .venv/bin/python playbook/bot.py setup || exit 1; fi
exec caffeinate -s .venv/bin/python playbook/watch.py --loop --bot
