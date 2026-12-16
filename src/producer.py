import argparse, json, time
from datetime import datetime, timezone
import pandas as pd
from kafka import KafkaProducer

ap = argparse.ArgumentParser()
ap.add_argument('--file', default='data/S/raw/day_000_0.parquet')
ap.add_argument('--rate', type=int, default=100)
a = ap.parse_args()

df = pd.read_parquet(a.file)
for col in ('event_time', 'ingest_time'):
    df[col] = df[col].dt.strftime('%Y-%m-%dT%H:%M:%S.%fZ')

p = KafkaProducer(bootstrap_servers='localhost:9092')
t0 = time.time()
for i, rec in enumerate(df.to_dict('records')):
    wait = t0 + i / a.rate - time.time()
    if wait > 0:
        time.sleep(wait)
    rec['sent_at'] = datetime.now(timezone.utc).isoformat()
    p.send('air', json.dumps(rec).encode())
p.flush()
