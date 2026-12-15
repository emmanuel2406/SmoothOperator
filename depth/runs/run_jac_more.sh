#!/bin/zsh
# F8 on the F5 and F7 nets: jac_tail.py on the three weight-decay nets once run_d5wd.sh has finished, then on the two
# narrower nets once run_f7.sh has finished. CPU. Resumable through out/jac_tail.json.
cd "$(dirname "$0")/.."            # run from depth/
PY=.venv/bin/python
until grep -q "d5wd ALL DONE" out/queue_wd.log 2>/dev/null; do sleep 120; done
echo "=== jac wd start $(date)" >> out/queue_jac.log
$PY jac_tail.py gen100wd03 gen100wd1 gen100wd3 >> out/jac_tail.log 2>&1
echo "=== jac wd exit $? $(date)" >> out/queue_jac.log
until grep -q "f7 ALL DONE" out/queue_f7.log 2>/dev/null; do sleep 120; done
echo "=== jac f7 start $(date)" >> out/queue_jac.log
$PY jac_tail.py gen100c32 gen100c48 >> out/jac_tail.log 2>&1
echo "=== jac f7 exit $? $(date)" >> out/queue_jac.log
echo "=== jac ALL DONE $(date)" >> out/queue_jac.log
