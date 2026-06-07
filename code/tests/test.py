from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("Test")
    .master("local[*]")
    .getOrCreate()
)

print("Spark started successfully!")

data = [(1, "A"), (2, "B")]

df = spark.createDataFrame(data, ["id", "name"])

df.show()

spark.stop()

print("Spark stopped successfully!")