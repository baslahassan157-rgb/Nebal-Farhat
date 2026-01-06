import streamlit as st
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.clustering import KMeans

spark = SparkSession.builder \
    .appName("Cloud Distributed Data Processing Service") \
    .getOrCreate()

st.title("Cloud-Based Distributed Data Processing Service")

uploaded_file = st.file_uploader("Upload CSV Dataset", type="csv")

if uploaded_file:
    file_path = "/tmp/data.csv"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    df = spark.read.csv(file_path, header=True, inferSchema=True)

    st.write("Rows:", df.count())
    st.write("Columns:", len(df.columns))

    nulls = df.select([
        sum(col(c).isNull().cast("int")).alias(c) for c in df.columns
    ])
    st.subheader("Missing Values")
    st.dataframe(nulls.toPandas())

    st.subheader("Statistics")
    st.dataframe(df.describe().toPandas())

    numeric_cols = [
        c for c in df.columns
        if df.schema[c].dataType.simpleString() != "string"
    ]

    if len(numeric_cols) >= 2:
        label_col = numeric_cols[-1]
        features = numeric_cols[:-1]

        assembler = VectorAssembler(
            inputCols=features,
            outputCol="features"
        )

        data = assembler.transform(df) \
            .select("features", col(label_col).alias("label"))

        train, test = data.randomSplit([0.8, 0.2])

        lr = LinearRegression()
        lr_model = lr.fit(train)
        st.subheader("Linear Regression")
        st.write("RMSE:", lr_model.summary.rootMeanSquaredError)

        try:
            log = LogisticRegression()
            log_model = log.fit(train)
            st.subheader("Logistic Regression")
            st.write("Accuracy:", log_model.summary.accuracy)
        except:
            st.warning("Logistic Regression requires binary labels")

        kmeans = KMeans(k=3)
        model = kmeans.fit(data)
        st.subheader("KMeans Clustering")
        st.write(model.clusterCenters())
