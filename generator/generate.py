import argparse, hashlib, json, math, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--start', default='2026-01-01')
ap.add_argument('--end')
ap.add_argument('--n', type=int, default=5_000_000)
ap.add_argument('--out', required=True)
ap.add_argument('--batch-size', type=int, default=100_000)
ap.add_argument('--error', type=float, default=.01)
ap.add_argument('--dup', type=float, default=.01)
ap.add_argument('--late', type=float, default=.02)
ap.add_argument('--skew', type=float, default=0)
a = ap.parse_args()

NS, NZ = 300, 20
START = pd.Timestamp(a.start, tz='UTC')
DAYS = ((pd.Timestamp(a.end, tz='UTC') - START).days if a.end
        else math.ceil(a.n / (NS * 288)))
rng = np.random.default_rng(a.seed)

for x in ('raw', 'ref', 'truth'):
    os.makedirs(f'{a.out}/{x}', exist_ok=True)

def save(df, path):
    df.to_parquet(path, index=False, coerce_timestamps='us',
                  allow_truncated_timestamps=True)

zone = np.arange(NS) % NZ
if a.skew > 0:
    w = 1 / np.arange(1, NZ + 1) ** a.skew
    zone[3 * NZ:] = rng.choice(NZ, NS - 3 * NZ, p=w / w.sum())

zlat, zlon = rng.uniform(20.95, 21.10, NZ), rng.uniform(105.75, 105.90, NZ)
save(pd.DataFrame({'station_id': np.arange(NS), 'zone_id': zone,
    'lat': zlat[zone] + rng.normal(0, .005, NS),
    'lon': zlon[zone] + rng.normal(0, .005, NS)}), f'{a.out}/ref/station.parquet')

offset = rng.normal(0, 5, NS)
hours = pd.date_range(START, periods=DAYS * 24, freq='h')
wx = pd.MultiIndex.from_product([range(NZ), hours],
        names=['zone_id', 'hour_utc']).to_frame(index=False)
wx['wind_m_s'] = rng.gamma(2, 1.2, len(wx))
wx['rain_mm'] = np.where(rng.random(len(wx)) < .1, rng.exponential(3, len(wx)), 0)
save(wx, f'{a.out}/ref/weather.parquet')

ep = pd.DataFrame({'zone_id': rng.integers(0, NZ, 15),
    'start': hours[rng.choice(len(hours) - 3, 15, replace=False)]})
ep['end'] = ep.start + pd.to_timedelta(rng.integers(1, 4, 15), unit='h')
save(ep, f'{a.out}/truth/episode.parquet')

gaps = []
for s in rng.choice(NS, 5, replace=False):
    t = START + pd.Timedelta(hours=int(rng.integers(1, 18)))
    gaps.append((int(s), t, t + pd.Timedelta(hours=int(rng.integers(2, 6)))))
pd.DataFrame(gaps, columns=['station_id', 'start', 'end']).to_csv(
    f'{a.out}/truth/gaps.csv', index=False)

count = {'total': 0, 'error': 0, 'duplicate': 0, 'valid': 0, 'late': 0}
files = {}
for d in range(DAYS):
    r = np.random.default_rng([a.seed, d])
    slots = pd.date_range(START + pd.Timedelta(days=d), periods=288, freq='5min')
    df = pd.MultiIndex.from_product([range(NS), slots],
            names=['station_id', 'slot']).to_frame(index=False)
    n = len(df)
    sid = df.station_id.to_numpy()
    df['zone_id'] = zone[sid]
    df['hour_utc'] = df.slot.dt.floor('h')
    df = df.merge(wx, on=['zone_id', 'hour_utc'], how='left')
    h = (df.slot.dt.hour + df.slot.dt.minute / 60 + 7) % 24
    pm = (22 + offset[sid] + 15 * np.exp(-(h - 7.5) ** 2 / 2)
          + 18 * np.exp(-(h - 18) ** 2 / 3) + r.normal(0, 4, n))
    for e in ep.itertuples():
        pm[(df.zone_id == e.zone_id) & (df.slot >= e.start) & (df.slot < e.end)] += 60
    pm = np.where(df.rain_mm > 0, pm * .7, pm).clip(1)
    df['pm25_ug_m3'] = pm
    df['pm10_ug_m3'] = np.maximum(pm * 1.6 + r.normal(0, 5, n), pm)
    df['temp_c'] = 22 + 5 * np.sin((h - 9) / 24 * 2 * np.pi) + r.normal(0, 1, n)
    df['humidity_pct'] = r.uniform(55, 95, n)
    df['event_time'] = df.slot + pd.to_timedelta(r.integers(0, 60, n), unit='s')
    epoch = (df.slot - pd.Timestamp(0, tz='UTC')) // pd.Timedelta('1s')
    df['event_id'] = df.station_id.astype(str) + '-' + epoch.astype(str)
    if d == 0:
        for s, t1, t2 in gaps:
            df = df[~((df.station_id == s) & (df.slot >= t1) & (df.slot < t2))]
    df = df.reset_index(drop=True)
    n = len(df)
    delay = r.integers(1, 6, n)
    late = r.random(n) < a.late
    delay[late] = r.integers(300, 2700, late.sum())
    df['ingest_time'] = df.event_time + pd.to_timedelta(delay, unit='s')
    u = r.random(n)
    df.loc[u < a.error / 2, 'pm25_ug_m3'] *= -1
    df.loc[(u >= a.error / 2) & (u < a.error), 'humidity_pct'] = 130
    df = pd.concat([df, df.sample(frac=a.dup, random_state=d)])
    bad = (df.pm25_ug_m3 < 0) | (df.humidity_pct > 100)
    dup = int(df[~bad].event_id.duplicated().sum())
    count['total'] += len(df)
    count['error'] += int(bad.sum())
    count['duplicate'] += dup
    count['valid'] += int((~bad).sum()) - dup
    count['late'] += int(late.sum())
    cols = ['event_id', 'station_id', 'event_time', 'ingest_time',
            'pm25_ug_m3', 'pm10_ug_m3', 'temp_c', 'humidity_pct']
    df = df[cols].sort_values('ingest_time')
    for i in range(0, len(df), a.batch_size):
        path = f'{a.out}/raw/day_{d:03d}_{i // a.batch_size}.parquet'
        save(df.iloc[i:i + a.batch_size], path)
        with open(path, 'rb') as f:
            files[os.path.basename(path)] = hashlib.sha256(f.read()).hexdigest()

with open(f'{a.out}/truth/manifest.json', 'w') as f:
    json.dump({'args': vars(a), 'days': DAYS, 'count': count, 'sha256': files}, f, indent=2)
