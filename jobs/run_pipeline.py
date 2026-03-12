import yaml
from pyspark.sql import SparkSession
from delta.tables import DeltaTable
from pyspark.sql.functions import monotonically_increasing_id, input_file_name

# -----------------------------
# 1️⃣ Initialize SparkSession
# -----------------------------
spark = SparkSession.builder \
    .appName("Incremental Delta ETL Framework") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()

# -----------------------------
# 2️⃣ Load Config
# -----------------------------
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

# -----------------------------
# 3️⃣ Helper Functions
# -----------------------------
def load_new_files(source_path, bronze_path):
    """
    Load new files from landing into Bronze layer incrementally.
    Tracks processed files using 'source_file' column.
    """
    # Read all CSVs from landing
    df_new = spark.read.option("header", "true").csv(source_path + "/*.csv")
    # Add a column to track source file
    df_new = df_new.withColumn("source_file", input_file_name())

    # Check if Bronze Delta exists
    if DeltaTable.isDeltaTable(spark, bronze_path):
        bronze_df = DeltaTable.forPath(spark, bronze_path).toDF()
        processed_files = [row.source_file for row in bronze_df.select("source_file").distinct().collect()]
        # Keep only new files
        df_new = df_new.filter(~df_new.source_file.isin(processed_files))

    if df_new.rdd.isEmpty():
        print(f"No new files to process in {source_path}")
        return None

    # Append new rows to Bronze
    df_new.write.format("delta").mode("append").save(bronze_path)
    print(f"{df_new.count()} new rows loaded to Bronze from {source_path}")
    return df_new

def merge_dimension(df_new, silver_path, merge_keys, surrogate_key):
    """
    Merge Bronze data into Dimension table with surrogate keys
    """
    # Add surrogate key
    df_new = df_new.withColumn(surrogate_key, monotonically_increasing_id())

    if DeltaTable.isDeltaTable(spark, silver_path):
        delta_table = DeltaTable.forPath(spark, silver_path)
        merge_condition = " AND ".join([f"target.{k} = source.{k}" for k in merge_keys])
        delta_table.alias("target").merge(
            df_new.alias("source"),
            merge_condition
        ).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()
    else:
        df_new.write.format("delta").mode("overwrite").save(silver_path)

def merge_fact(df_new, silver_path, dimension_lookups, merge_keys):
    """
    Merge fact table: map natural keys to surrogate keys from dimension tables
    """
    for dim_name, mapping in dimension_lookups.items():
        for map_rule in mapping:
            natural_key, surrogate_key = map_rule.split("->")
            natural_key = natural_key.strip()
            surrogate_key = surrogate_key.strip()
            dim_df = DeltaTable.forPath(spark, config["tables"][dim_name]["silver_path"]).toDF()
            df_new = df_new.join(dim_df.select(natural_key, surrogate_key), on=natural_key, how="left")

    if DeltaTable.isDeltaTable(spark, silver_path):
        delta_table = DeltaTable.forPath(spark, silver_path)
        merge_condition = " AND ".join([f"target.{k} = source.{k}" for k in merge_keys])
        delta_table.alias("target").merge(
            df_new.alias("source"),
            merge_condition
        ).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()
    else:
        df_new.write.format("delta").mode("overwrite").save(silver_path)

# -----------------------------
# 4️⃣ Run ETL for All Tables
# -----------------------------
for table_name, table_config in config["tables"].items():
    print(f"Processing table: {table_name}")

    df_new = load_new_files(table_config["source_path"], table_config["bronze_path"])
    if df_new is None:
        continue

    if table_name != "sales":
        merge_dimension(
            df_new,
            table_config["silver_path"],
            table_config["merge_keys"],
            table_config["surrogate_key"]
        )
    else:
        merge_fact(
            df_new,
            table_config["silver_path"],
            table_config.get("dimension_lookups", {}),
            table_config["merge_keys"]
        )

spark.stop()
print("ETL finished successfully")