import pandas as pd
import streamlit as st

def load(name):
    return pd.read_parquet(f'data/export/L/{name}')

station, z, s, gaps = [load(x) for x in ('station', 'zone_hour', 'station_hour', 'gaps')]
for df in (z, s):
    df['local'] = df.hour_utc + pd.Timedelta(hours=7)
gaps['local'] = gaps.event_time + pd.Timedelta(hours=7)

zone = st.sidebar.selectbox('Khu vực', sorted(station.zone_id.unique()))
day = st.sidebar.date_input('Ngày', z.local.min().date())

zd = z[(z.zone_id == zone) & (z.local.dt.date == day)].sort_values('local')
sd = s[(s.zone_id == zone) & (s.local.dt.date == day)]
pts = station[station.zone_id == zone]
gd = gaps[gaps.station_id.isin(pts.station_id) & (gaps.local.dt.date == day)]

st.title('Giám sát PM2.5 (ngưỡng mô phỏng, không phải AQI)')
k1, k2, k3 = st.columns(3)
k1.metric('Giờ cảnh báo', int((zd.status == 'ALERT').sum()))
k2.metric('Giờ thiếu dữ liệu', int((zd.status == 'INSUFFICIENT_DATA').sum()))
k3.metric('Trạm mất tín hiệu', gd.station_id.nunique())

pts = pts.merge(sd.groupby('station_id').pm25.mean().reset_index(), on='station_id', how='left')
pts['color'] = pts.pm25.map(lambda v: '#888888' if pd.isna(v)
                            else '#d62728' if v > 50 else '#2ca02c')
st.map(pts, latitude='lat', longitude='lon', color='color')
st.line_chart(zd.set_index('local')['pm25'])
st.dataframe(zd[['local', 'pm25', 'n_stations', 'n_samples', 'status']])
st.dataframe(gd[['station_id', 'local', 'gap_min']])
