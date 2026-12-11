#!/bin/bash
# 큐가 비면 다음 묶음 5개 제출. nohup bash autowave.sh 4 49 > logs/autowave.log 2>&1 &
cd /data/leecg1219/vlmgate/vlmgate_repro
k=$1; END=$2
while [ $k -le $END ]; do
  while [ $(squeue -h -u $USER | wc -l) -gt 0 ]; do sleep 300; done
  e=$((k+4)); [ $e -gt $END ] && e=$END
  echo "[$(date)] wave $k-$e"; bash wave.sh $k $e
  k=$((e+1)); sleep 600
done
echo "[$(date)] all waves submitted"
