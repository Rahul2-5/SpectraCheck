#!/bin/bash
# The large photos among the older pictures, as soon as the video job is done.
S=/tmp/claude-0/s/794284144744/scratchpad; while pgrep -f "stream.py disk:video:train" > /dev/null; do sleep 5; done; exec bash $S/v6/qa.sh "older 1 2 older"
