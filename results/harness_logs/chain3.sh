set -e
cd /c/Dev/Personal/ai624-grp1-a1
export PYTHONIOENCODING=utf-8
harness/run_h_host.sh h3-test-host test 8091 --cap-strings 160 > results/harness_logs/h3-test.log 2>&1
harness/run_h_host.sh h13-dev-host dev 8091 --cap-strings 160 --dedup-text > results/harness_logs/h13-dev.log 2>&1
echo CHAIN DONE
