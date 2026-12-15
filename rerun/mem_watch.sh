#!/bin/zsh
# Runs a command and kills it once its memory footprint (top's MEM, as Activity Monitor shows it) passes CAP_GB.
# Usage: mem_watch.sh CAP_GB LOGFILE command args...  Exit status: the command's, or 137 if killed.
unsetopt BG_NICE                                   # zsh would run the job at nice +5, which macOS starves on battery
cap=$1; logf=$2; shift 2
"$@" >> "$logf" 2>&1 &
pid=$!
peak=0
while kill -0 $pid 2>/dev/null; do
  gb=$(top -l 1 -pid $pid -stats mem 2>/dev/null | tail -1 | awk '{v=$1; gsub(/[+-]$/,"",v); u=substr(v,length(v)); n=v+0;
       if(u=="G") print n; else if(u=="M") print n/1024; else if(u=="K") print n/1048576; else print 0}')
  (( gb > peak )) && peak=$gb
  if (( gb > cap )); then
    echo "mem_watch: footprint $gb GB above $cap GB, killing $pid" >> "$logf"
    kill $pid; sleep 5; kill -9 $pid 2>/dev/null; echo "mem_watch: peak $peak GB" >> "$logf"; exit 137
  fi
  sleep 10
done
wait $pid; st=$?
echo "mem_watch: peak $peak GB" >> "$logf"
exit $st
