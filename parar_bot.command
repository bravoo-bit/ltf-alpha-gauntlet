#!/bin/bash
# Botón de parada: cierra todas las posiciones de la cuenta de pruebas, cancela las órdenes y no deja entrar más.
cd "$(dirname "$0")" || exit 1
.venv/bin/python playbook/bot.py stop
echo "Para volver a encenderlo: .venv/bin/python playbook/bot.py resume"
