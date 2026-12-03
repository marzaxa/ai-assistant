#!/usr/bin/env bash
exec "/usr/local/bin/python" "$(dirname "$0")/nn_server.py" serve
