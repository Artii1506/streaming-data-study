from pyspark.sql import functions as F

def with_reason(df):
    c = F.col
    reason = (F.when(c('event_id').isNull() | c('station_id').isNull() | c('event_time').isNull(), 'NULL_KEY')
        .when(c('pm25_ug_m3').isNull() | (c('pm25_ug_m3') < 0), 'BAD_PM25')
        .when(c('pm10_ug_m3').isNull() | (c('pm10_ug_m3') < 0), 'BAD_PM10')
        .when(c('humidity_pct').isNull() | ~c('humidity_pct').between(0, 100), 'BAD_HUMIDITY'))
    return df.withColumn('reason', reason)

def zone_hour(clean, st):
    sh = (clean.groupBy('station_id', F.date_trunc('hour', 'event_time').alias('hour_utc'))
          .agg(F.avg('pm25_ug_m3').alias('pm25'), F.count('*').alias('n')))
    zh = (sh.filter('n >= 6').join(F.broadcast(st), 'station_id')
          .groupBy('zone_id', 'hour_utc')
          .agg(F.avg('pm25').alias('pm25'), F.sum('n').alias('n_samples'),
               F.count('*').alias('n_stations')))
    return sh, zh

def add_status(zh):
    return zh.withColumn('status',
        F.when(F.col('n_stations') < 3, 'INSUFFICIENT_DATA')
         .when(F.col('pm25') > 50, 'ALERT').otherwise('NORMAL'))
