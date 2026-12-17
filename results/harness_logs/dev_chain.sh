set -e
cd /c/Dev/Personal/ai624-grp1-a1
export PYTHONIOENCODING=utf-8
harness/run_h_host.sh s11-ref-dev-host dev 8091 > results/harness_logs/s11-ref-dev.log 2>&1
harness/run_h_host.sh h12-dev-host dev 8091 --dedup-calls --dedup-text > results/harness_logs/h12-dev.log 2>&1
harness/run_h_host.sh h123-dev-host dev 8091 --dedup-calls --dedup-text --cap-strings 160 > results/harness_logs/h123-dev.log 2>&1
echo CHAIN DONE
