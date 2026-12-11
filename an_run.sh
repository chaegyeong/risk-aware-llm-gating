#!/bin/bash
source /data/leecg1219/vlmgate/env.sh; cd /data/leecg1219/vlmgate/vlmgate_repro
D=$1
python3 -c "import pandas as pd,glob,sys; d=sys.argv[1]; pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(d+'/*.parquet'))]).to_parquet(d+'_all.parquet')" $D
python3 event_tables.py ${D}_all.parquet; python3 event_level.py ${D}_all.parquet
