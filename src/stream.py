import json, time
from pyspark.sql import SparkSession, functions as F
from rules import with_reason

H = 'hdfs://namenode:9000'
spark = (SparkSession.builder.appName('air-stream')
    .config('spark.sql.session.timeZone', 'UTC')
    .config('spark.sql.shuffle.partitions', '6').getOrCreate())

schema = ('event_id string, station_id long, event_time timestamp, ingest_time timestamp, '
          'pm25_ug_m3 double, pm10_ug_m3 double, temp_c double, humidity_pct double, sent_at timestamp')

air = (spark.readStream.format('kafka')
    .option('kafka.bootstrap.servers', 'kafka:29092')
    .option('subscribe', 'air').option('startingOffsets', 'earliest').load()
    .select(F.from_json(F.col('value').cast('string'), schema).alias('d'))
    .select('d.*'))

checked = with_reason(air)
good = (checked.filter('reason IS NULL').drop('reason')
        .withWatermark('event_time', '30 minutes')
        .dropDuplicatesWithinWatermark(['event_id']))

def write(df, path, name):
    return (df.writeStream.queryName(name).format('parquet')
        .option('path', H + path)
        .option('checkpointLocation', f'{H}/ckpt/{name}')
        .trigger(processingTime='10 seconds').start())

write(air, '/raw/stream', 'raw')
silver = write(good, '/silver', 'silver')
write(checked.filter('reason IS NOT NULL'), '/quarantine', 'quarantine')

while silver.isActive:
    time.sleep(10)
    p = silver.lastProgress
    if p:
        print(json.dumps({'ts': p['timestamp'], 'rows_s': p.get('processedRowsPerSecond'),
            'backlog': p['sources'][0].get('metrics', {}).get('maxOffsetsBehindLatest'),
            'late_dropped': sum(s.get('numRowsDroppedByWatermark', 0)
                                for s in p.get('stateOperators', []))}), flush=True)
