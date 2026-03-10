from pyspark import SparkConf
from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.stat import Correlation
from pyspark.ml import Pipeline
import numpy as np
import pandas as pd
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator



if __name__ == "__main__":
    conf = SparkConf()
    conf.setMaster("local[*]")
    conf.setAppName("exploracion")
    spark = SparkSession.builder.config(conf=conf).getOrCreate()

    DFread = spark.read.csv("train.csv", sep=",", header=True, inferSchema=True)
    DFtrain = DFread.na.fill(0)
    DFread2 = spark.read.csv("test.csv", sep=",", header=True, inferSchema=True)
    DFtest = DFread2.na.fill(0)
    # DFtrain.show(5)
    # DFmatrix.show(5)
    # DFtrain.printSchema()

# ELABORACIÓN DE LA MATRIZ DE CORRELACION
# 1. columnas categoricas
categorical_cols = ["Sex", "Embarked"]
# 2. columnas numericas
numeric_cols = ["Survived" ,"Pclass", "Age", "SibSp", "Parch", "Fare"]

# 3. Creacion de StringIndexers para cada columna categorica
indexers = [StringIndexer(inputCol=c, outputCol=c+"_index", handleInvalid="keep")
            for c in categorical_cols]

# 4. Update the assembler to use the new indexed column names
indexed_categorical_cols = [c+"_index" for c in categorical_cols]
# print(indexed_categorical_cols)

assembler = VectorAssembler(inputCols=numeric_cols + indexed_categorical_cols,
                            outputCol="features")

# 5. Build and run the pipeline
pipeline = Pipeline(stages=indexers + [assembler])
model = pipeline.fit(DFtrain)
transformed_train = model.transform(DFtrain)
# transformed_train.show(5)

# 6. Computar la matriz
matrix = Correlation.corr(transformed_train, "features").head()
correlation_matrix = matrix[0].toArray()
# np.set_printoptions(precision=2, suppress=True)
# print(correlation_matrix)

# 7. creación y visualizacion de la matriz de correlación como un pandas DataFrame
# 8. listado de las columnas en el input order del assembler
column_names = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare", "Sex", "Embarked"]
df_corr = pd.DataFrame(correlation_matrix, columns=column_names, index=column_names)
print(" \n\n MATRIZ DE CORRELACION")
print(df_corr.round(2))

# *** APLICACION DE ALGORITMOS DE Spark MLlib ***

# Indexacion de las columnas categoricas necesarias para los modelos
categorical_cols = ["Sex", "Embarked"]
output_cols = ["Sex_index", "Embarked_index"]
indexer = StringIndexer(inputCols=categorical_cols, outputCols=output_cols, handleInvalid="keep")
indexer_model = indexer.fit(DFtrain)
indexed_train = indexer_model.transform(DFtrain)

selected_data = indexed_train.select("Pclass", "Age", "SibSp", "Parch",
                                     "Fare", "Sex_index", "Embarked_index", "Survived")
assembler = VectorAssembler(inputCols=["Pclass", "Age", "SibSp", "Parch", "Fare",
                                       "Sex_index", "Embarked_index"], outputCol="features")
transformed_train = assembler.transform(selected_data)

train, test = transformed_train.randomSplit([0.7, 0.3], seed=42)

# creacion de la instancia del Random Forest
rf = RandomForestClassifier(labelCol="Survived", featuresCol="features", numTrees=100)
# encajar el modelo con los datos de entrenamiento
rf_model = rf.fit(train)
# print(rf_model)
# print(rf_model.featureImportances)

# hacer predicciones
RFpredictions = rf_model.transform(test)
# visualizacion del dataFrame generado por Random Forest
print(" \n\n DataFrame generado por Random Forest")
RFpredictions.show(5)

# evaluacion del modelo
evaluator = MulticlassClassificationEvaluator(
    labelCol="Survived", predictionCol="prediction", metricName="accuracy")
accuracy = evaluator.evaluate(RFpredictions)
print(f" \n\n Random Forest Accuracy: {accuracy:.2%}")

# APLICACION DEL ALGORITMO Gradient-Boosted Trees

gbt = GBTClassifier(labelCol="Survived", featuresCol="features", maxIter=20, stepSize=0.1)
gbt_model = gbt.fit(train)
gbt_predictions = gbt_model.transform(test)
# evaluacion del modelo
evaluator = MulticlassClassificationEvaluator(
    labelCol="Survived", predictionCol="prediction", metricName="accuracy")
accuracy = evaluator.evaluate(gbt_predictions)
print(f"Gradient-Boosted Trees Accuracy: {accuracy:.2%}")

# APLICACION DEL ALGORITMO Logistic Regression

lr = LogisticRegression(labelCol="Survived", featuresCol="features",
                        maxIter=10, regParam=0.3, elasticNetParam=0.8)
lr_model = lr.fit(train)
LRpredictions = lr_model.transform(test)
# evaluacion del modelo
evaluator = MulticlassClassificationEvaluator(
    labelCol="Survived", predictionCol="prediction", metricName="accuracy")
accuracy = evaluator.evaluate(LRpredictions)
print(f"Logistic Regression Accuracy: {accuracy:.2%}")

