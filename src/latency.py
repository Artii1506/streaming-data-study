from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.config('spark.sql.session.timeZone', 'UTC').getOrCreate()
df = spark.read.parquet('hdfs://namenode:9000/silver').select(
    (F.col('_metadata.file_modification_time').cast('double')
     - F.col('sent_at').cast('double')).alias('s'))
print('p50, p95 (giây):', df.approxQuantile('s', [.5, .95], .001))
