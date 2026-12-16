import sys
from datetime import datetime
import pytest
from pyspark.sql import SparkSession

sys.path.insert(0, 'src')
from rules import with_reason, zone_hour, add_status

@pytest.fixture(scope='module')
def spark():
    return SparkSession.builder.master('local[2]').getOrCreate()

def test_average_and_insufficient(spark):
    t = datetime(2026, 1, 1, 8)
    rows = [(1, t, 40.0)] * 12 + [(2, t, 100.0)] * 6
    clean = spark.createDataFrame(rows, 'station_id long, event_time timestamp, pm25_ug_m3 double')
    st = spark.createDataFrame([(1, 0), (2, 0)], 'station_id long, zone_id long')
    row = add_status(zone_hour(clean, st)[1]).first()
    assert row.pm25 == 70 and row.status == 'INSUFFICIENT_DATA'

def test_bad_pm25(spark):
    df = spark.createDataFrame([('a', 1, datetime(2026, 1, 1), -1.0, 5.0, 60.0)],
        'event_id string, station_id long, event_time timestamp, '
        'pm25_ug_m3 double, pm10_ug_m3 double, humidity_pct double')
    assert with_reason(df).first().reason == 'BAD_PM25'

def test_threshold_is_strict(spark):
    zh = spark.createDataFrame([(50.0, 3)], 'pm25 double, n_stations long')
    assert add_status(zh).first().status == 'NORMAL'
