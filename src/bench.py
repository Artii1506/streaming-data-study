import sys, time, statistics
from pyspark.sql import SparkSession, functions as F
from rules import zone_hour

H = 'hdfs://namenode:9000'
tag = sys.argv[1]
spark = (SparkSession.builder.appName(f'bench-{tag}')
    .config('spark.sql.session.timeZone', 'UTC').getOrCreate())

st = spark.read.parquet(f'{H}/ref/{tag}/station.parquet')
clean = spark.read.parquet(f'{H}/clean/{tag}')
n = clean.count()
clean.repartition(8).write.mode('overwrite').parquet(f'{H}/bench/{tag}/flat')

for layout, path in [('flat', f'/bench/{tag}/flat'), ('by_day', f'/clean/{tag}')]:
    times = []
    for i in range(4):
        spark.catalog.clearCache()
        t = time.perf_counter()
        df = spark.read.parquet(H + path).filter(F.col('day') == F.lit('2026-01-02').cast('date'))
        rows = zone_hour(df, st)[1].collect()
        if i:
            times.append(time.perf_counter() - t)
    med = statistics.median(times)
    print(f'{tag},{layout},records={n},median_s={med:.2f},records_s={n / med:.0f},'
          f'partitions={df.rdd.getNumPartitions()},result_rows={len(rows)}')
