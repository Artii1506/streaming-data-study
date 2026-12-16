import sys
from pyspark.sql import SparkSession, Window, functions as F
from rules import with_reason, zone_hour, add_status

H = 'hdfs://namenode:9000'
tag, src = sys.argv[1], sys.argv[2]

spark = (SparkSession.builder.appName(f'batch-{tag}')
    .config('spark.sql.session.timeZone', 'UTC').getOrCreate())

air = spark.read.parquet(H + src)
st = spark.read.parquet(f'{H}/ref/{tag}/station.parquet')
wx = spark.read.parquet(f'{H}/ref/{tag}/weather.parquet')
ep = spark.read.parquet(f'{H}/ref/{tag}/episode.parquet')

def out(df, name):
    df.write.mode('overwrite').parquet(f'{H}/gold/{tag}/{name}')

r = with_reason(air).cache()
total, error = r.count(), r.filter('reason IS NOT NULL').count()
ok = r.filter('reason IS NULL').drop('reason')
clean = ok.dropDuplicates(['event_id']).withColumn('day', F.to_date('event_time'))
clean.write.mode('overwrite').partitionBy('day').parquet(f'{H}/clean/{tag}')
r.filter('reason IS NOT NULL').write.mode('overwrite').parquet(f'{H}/quarantine_batch/{tag}')

clean = spark.read.parquet(f'{H}/clean/{tag}')
valid = clean.count()
print('total', total, 'error', error, 'duplicate', total - error - valid, 'valid', valid)

sh, zh = zone_hour(clean, st)
hour = F.date_trunc('hour', 'event_time').alias('hour_utc')
grid = st.select('zone_id').distinct().crossJoin(clean.select(hour).distinct())
zh = add_status(grid.join(zh, ['zone_id', 'hour_utc'], 'left')
                .fillna(0, ['n_samples', 'n_stations'])).cache()

out(st, 'station')
out(sh.join(st, 'station_id'), 'station_hour')
out(zh, 'zone_hour')

w = Window.partitionBy('station_id').orderBy('event_time')
end = air.agg(F.max('event_time')).first()[0]
gap = (air.select('station_id', 'event_time', F.lead('event_time').over(w).alias('next'))
       .withColumn('next', F.coalesce('next', F.lit(end)))
       .withColumn('gap_min', (F.unix_timestamp('next') - F.unix_timestamp('event_time')) / 60)
       .filter('gap_min > 15'))
out(gap, 'gaps')

j = zh.filter('n_stations >= 3').join(F.broadcast(wx), ['zone_id', 'hour_utc'])
out(j.select(F.corr('pm25', 'rain_mm').alias('corr_rain'),
             F.corr('pm25', 'wind_m_s').alias('corr_wind')), 'corr')
out(j.groupBy((F.col('rain_mm') > 0).alias('rain'))
     .agg(F.avg('pm25').alias('pm25'), F.count('*').alias('hours')), 'rain_compare')

daily = (j.groupBy(F.expr('to_date(hour_utc + INTERVAL 7 HOURS)').alias('day'), 'zone_id')
         .agg(F.avg('pm25').alias('pm25')))
rank = Window.partitionBy('day').orderBy(F.desc('pm25'))
out(daily.withColumn('rank', F.row_number().over(rank)).filter('rank <= 5'), 'top_daily')

alerts = zh.filter("status = 'ALERT'")
cond = ((alerts.zone_id == ep.zone_id) & (alerts.hour_utc >= ep.start)
        & (alerts.hour_utc < ep.end))
print('episode phat hien', ep.join(alerts, cond, 'left_semi').count(), '/', ep.count(),
      '- canh bao ngoai episode', alerts.join(ep, cond, 'left_anti').count())
