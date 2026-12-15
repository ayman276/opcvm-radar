# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # OPCVM Radar - 02. Gold, modele Spark MLlib et radar
# MAGIC **Question** : quelles categories d'OPCVM risquent une decollecte nette la semaine prochaine
# MAGIC (souscriptions < rachats) ?
# MAGIC
# MAGIC Prerequis : le notebook 01 a ete execute (table Silver remplie).
# MAGIC Ce notebook : 1) construit la table Gold, 2) compare des references simples (baselines)
# MAGIC et trois modeles MLlib, 3) produit le radar de la semaine suivante.

# COMMAND ----------

import os
import math
import shutil
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import (LogisticRegression, RandomForestClassifier,
                                       GBTClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

spark = SparkSession.builder.appName("opcvm-radar-modele").getOrCreate()
SUR_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ

if SUR_DATABRICKS:
    BASE = Path("/Volumes/workspace/default/opcvm")
    FORMAT, PREFIXE = "delta", "workspace.default."
else:
    BASE = Path(os.environ.get("OPCVM_BASE", "data/spark")).resolve()
    FORMAT, PREFIXE = "parquet", ""

SILVER = f"{PREFIXE}opcvm_silver"
GOLD = f"{PREFIXE}opcvm_gold"
RADAR = f"{PREFIXE}opcvm_radar"
BACKTEST = f"{PREFIXE}opcvm_backtest"

if not SUR_DATABRICKS and not spark.catalog.tableExists(SILVER):
    # En local, chaque execution Python a son propre catalogue : on relit les fichiers Silver.
    spark.read.parquet("spark-warehouse/opcvm_silver").createOrReplaceTempView(SILVER)
    for t in ("opcvm_gold", "opcvm_radar", "opcvm_backtest"):   # sorties d'une execution precedente
        shutil.rmtree(f"spark-warehouse/{t}", ignore_errors=True)

# CSV lus par l'application : dossier data/resultats du depot (en local) ou volume Databricks
EXPORT = (BASE / "resultats") if SUR_DATABRICKS else Path("data/resultats").resolve()
EXPORT.mkdir(parents=True, exist_ok=True)

# Variables numeriques connues a la fin de la semaine t, pour predire la semaine t+1
NUMERIQUES = ["taux_flux_pct", "taux_l1", "taux_l2", "taux_l3", "taux_moy4", "taux_vol4",
              "decollecte", "nb_decol4", "variation_hebdo_pct", "variation_l1",
              "cible_fin_trimestre", "cible_fin_mois"]
SEED = 42

# COMMAND ----------

# MAGIC %md ## 1. Table Gold : une ligne = une categorie a la fin d'une semaine
# MAGIC * `cible` = 1 si la semaine **suivante** est en decollecte nette.
# MAGIC * Les variables ne contiennent que de l'information connue a la fin de la semaine t
# MAGIC   (flux, retards `l1..l3`, moyenne et volatilite sur 4 semaines) plus le **calendrier**
# MAGIC   de la semaine a predire (fin de mois, fin de trimestre).
# MAGIC * Les paires separees par une semaine manquante sont exclues de l'apprentissage.

# COMMAND ----------

def construire_gold():
    w = Window.partitionBy("categorie").orderBy("date")
    w4 = w.rowsBetween(-3, 0)
    gold = (spark.table(SILVER)
            .withColumn("taux_l1", F.lag("taux_flux_pct", 1).over(w))
            .withColumn("taux_l2", F.lag("taux_flux_pct", 2).over(w))
            .withColumn("taux_l3", F.lag("taux_flux_pct", 3).over(w))
            .withColumn("taux_moy4", F.avg("taux_flux_pct").over(w4))
            .withColumn("taux_vol4", F.stddev("taux_flux_pct").over(w4))
            .withColumn("nb_decol4", F.sum("decollecte").over(w4))
            .withColumn("variation_l1", F.lag("variation_hebdo_pct", 1).over(w))
            .withColumn("date_l3", F.lag("date", 3).over(w))
            .withColumn("date_suiv", F.lead("date", 1).over(w))
            .withColumn("cible", F.lead("decollecte", 1).over(w).cast("double"))
            # calendrier de la semaine a predire (connu a l'avance)
            .withColumn("cible_fin_mois",
                        (F.month(F.date_add("date", 7)) != F.month(F.date_add("date", 14))).cast("int"))
            .withColumn("cible_fin_trimestre",
                        (F.quarter(F.date_add("date", 7)) != F.quarter(F.date_add("date", 14))).cast("int"))
            .withColumn("historique_ok", F.datediff("date", "date_l3") <= 25)
            .withColumn("cible_ok", F.datediff("date_suiv", "date") <= 11))
    gold.write.format(FORMAT).mode("overwrite").saveAsTable(GOLD)
    return spark.table(GOLD)


gold = construire_gold()
apprentissage = gold.where("cible IS NOT NULL AND cible_ok AND historique_ok")
print(f"Gold : {gold.count()} lignes, dont {apprentissage.count()} exemples exploitables")

# COMMAND ----------

# Decoupage chronologique : jamais aleatoire (on ne predit pas le passe avec le futur)
dates = [r["date"] for r in apprentissage.select("date").distinct().orderBy("date").collect()]
DEBUT_VALID = dates[int(len(dates) * 0.55)]
DEBUT_TEST = dates[int(len(dates) * 0.75)]
print("train      : avant", DEBUT_VALID)
print("validation :", DEBUT_VALID, "->", DEBUT_TEST, "(exclu)")
print("test       : a partir du", DEBUT_TEST)

train = apprentissage.where(F.col("date") < F.lit(DEBUT_VALID))
valid = apprentissage.where((F.col("date") >= F.lit(DEBUT_VALID)) & (F.col("date") < F.lit(DEBUT_TEST)))
test = apprentissage.where(F.col("date") >= F.lit(DEBUT_TEST))
train_valid = apprentissage.where(F.col("date") < F.lit(DEBUT_TEST))
print("exemples   :", train.count(), "/", valid.count(), "/", test.count())

# COMMAND ----------

def metriques(df, nom, score, pred):
    """Exactitude, precision / rappel de la decollecte et AUC."""
    r = df.agg(
        F.count("*").alias("n"),
        F.avg((F.col(pred) == F.col("cible")).cast("double")).alias("exactitude"),
        F.sum(((F.col(pred) == 1) & (F.col("cible") == 1)).cast("int")).alias("vp"),
        F.sum(((F.col(pred) == 1) & (F.col("cible") == 0)).cast("int")).alias("fp"),
        F.sum(((F.col(pred) == 0) & (F.col("cible") == 1)).cast("int")).alias("fn"),
    ).first()
    precision = r["vp"] / (r["vp"] + r["fp"]) if (r["vp"] + r["fp"]) else float("nan")
    rappel = r["vp"] / (r["vp"] + r["fn"]) if (r["vp"] + r["fn"]) else float("nan")
    auc = BinaryClassificationEvaluator(labelCol="cible", rawPredictionCol=score,
                                        metricName="areaUnderROC").evaluate(df)
    return {"modele": nom, "exactitude": round(r["exactitude"], 3),
            "precision": round(precision, 3), "rappel": round(rappel, 3),
            "auc": round(auc, 3), "n": r["n"]}


def avec_baselines(df, reference):
    """Ajoute les scores des trois references, calcules sur `reference`."""
    p_cat = reference.groupBy("categorie").agg(F.avg("cible").alias("p_cat"))
    p_cal = reference.groupBy("categorie", "cible_fin_trimestre").agg(F.avg("cible").alias("p_cal"))
    out = (df.join(p_cat, "categorie", "left")
             .join(p_cal, ["categorie", "cible_fin_trimestre"], "left")
             .withColumn("s_pers", F.col("decollecte").cast("double"))
             .withColumn("s_maj", F.col("p_cat"))
             .withColumn("s_cal", F.coalesce(F.col("p_cal"), F.col("p_cat"))))
    for s in ("pers", "maj", "cal"):
        out = out.withColumn(f"p_{s}", (F.col(f"s_{s}") >= 0.5).cast("double"))
    return out


def tableau_baselines(df, reference):
    b = avec_baselines(df, reference).cache()
    return [metriques(b, "persistance", "s_pers", "p_pers"),
            metriques(b, "majoritaire par categorie", "s_maj", "p_maj"),
            metriques(b, "calendrier (categorie x fin de trimestre)", "s_cal", "p_cal")]

# COMMAND ----------

def pipeline(classifieur):
    return Pipeline(stages=[
        StringIndexer(inputCol="categorie", outputCol="cat_idx"),
        OneHotEncoder(inputCols=["cat_idx"], outputCols=["cat_vec"], dropLast=False),
        VectorAssembler(inputCols=["cat_vec"] + NUMERIQUES, outputCol="features",
                        handleInvalid="keep"),
        classifieur])


CANDIDATS = {
    "regression logistique": LogisticRegression(labelCol="cible", regParam=0.1,
                                                elasticNetParam=0.0, maxIter=100),
    "foret aleatoire": RandomForestClassifier(labelCol="cible", numTrees=200, maxDepth=4,
                                              minInstancesPerNode=5, seed=SEED),
    "gradient boosting": GBTClassifier(labelCol="cible", maxIter=40, maxDepth=3,
                                       stepSize=0.1, seed=SEED),
}


def score_proba(df):
    """Probabilite de decollecte (classe 1) a partir de la colonne `probability`."""
    return df.withColumn("proba", vector_to_array("probability")[1])


resultats_valid = []
modeles_valid = {}
for nom, clf in CANDIDATS.items():
    m = pipeline(clf).fit(train)
    modeles_valid[nom] = m
    pred = score_proba(m.transform(valid))
    pred = pred.withColumn("pred", (F.col("proba") >= 0.5).cast("double"))
    resultats_valid.append(metriques(pred, nom, "proba", "pred"))

print("VALIDATION (choix du modele)")
tab_valid = pd.DataFrame(resultats_valid + tableau_baselines(valid, train))
print(tab_valid.to_string(index=False))
MEILLEUR = max(resultats_valid, key=lambda r: r["auc"])["modele"]
print("\nModele retenu (meilleure AUC en validation) :", MEILLEUR)

# COMMAND ----------

modele_final = pipeline(CANDIDATS[MEILLEUR]).fit(train_valid)
test_pred = score_proba(modele_final.transform(test)).withColumn(
    "pred", (F.col("proba") >= 0.5).cast("double")).cache()

lignes = [metriques(test_pred, f"MLlib : {MEILLEUR}", "proba", "pred")]
lignes += tableau_baselines(test, train_valid)
tab_test = pd.DataFrame(lignes)
print("TEST (semaines les plus recentes)")
print(tab_test.to_string(index=False))

n = int(tab_test["n"].iloc[0])
marge = 1.96 * math.sqrt(0.25 / n) * 100
print(f"\nMarge d'incertitude de l'exactitude sur {n} exemples : environ +/- {marge:.1f} points.")
print("Une difference plus petite que cette marge n'est pas concluante.")

# COMMAND ----------

import numpy as np

comp = (avec_baselines(test_pred, train_valid)
        .select("cible", "pred", "p_pers", "p_maj", "p_cal").toPandas())
rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(comp), size=(2000, len(comp)))
ok_modele = (comp["pred"] == comp["cible"]).to_numpy()
for nom, col in [("persistance", "p_pers"), ("majoritaire", "p_maj"), ("calendrier", "p_cal")]:
    ok_ref = (comp[col] == comp["cible"]).to_numpy()
    ecarts = (ok_modele[idx].mean(axis=1) - ok_ref[idx].mean(axis=1)) * 100
    bas, haut = np.percentile(ecarts, [2.5, 97.5])
    verdict = "ecart significatif" if bas > 0 else "ecart non concluant"
    print(f"Modele - {nom:12s}: {100*(ok_modele.mean()-ok_ref.mean()):+5.1f} points "
          f"(IC 95 % : {bas:+5.1f} ; {haut:+5.1f})  -> {verdict}")
print("Prudence : les 6 categories d'une meme semaine evoluent ensemble ; l'incertitude reelle "
      "est donc plus grande que ces intervalles.")

# COMMAND ----------

detail = (test_pred.groupBy("categorie")
          .agg(F.count("*").alias("n"),
               F.round(F.avg((F.col("pred") == F.col("cible")).cast("double")), 3).alias("exactitude"),
               F.round(F.avg("cible"), 3).alias("part_decollecte_reelle"))
          .orderBy("categorie").toPandas())
print(detail.to_string(index=False))

try:
    etapes = modele_final.stages
    noms = [f"cat_{l}" for l in etapes[0].labelsArray[0]] + NUMERIQUES
    if hasattr(etapes[-1], "featureImportances"):
        poids = list(etapes[-1].featureImportances.toArray())
        imp = pd.DataFrame({"variable": noms, "importance": poids}).sort_values(
            "importance", ascending=False).head(10)
        print("\nVariables les plus importantes")
        print(imp.round(3).to_string(index=False))
except Exception as e:  # certaines versions serverless n'exposent pas ces attributs
    print("Importances indisponibles :", type(e).__name__)

# COMMAND ----------

def niveau(p):
    return F.when(p >= 0.6, "Eleve").when(p >= 0.45, "Moyen").otherwise("Faible")


def scorer(modele):
    g = construire_gold()
    w = Window.partitionBy("categorie")
    dernieres = (g.withColumn("derniere", F.max("date").over(w))
                  .where("date = derniere AND historique_ok"))
    radar = (score_proba(modele.transform(dernieres))
             .select("categorie", F.col("date").alias("derniere_semaine"),
                     F.date_add("date", 7).alias("semaine_predite"),
                     F.round("proba", 3).alias("proba_decollecte"),
                     niveau(F.col("proba")).alias("niveau_risque"),
                     F.round("taux_flux_pct", 2).alias("taux_flux_pct_cette_semaine"),
                     F.col("cible_fin_trimestre").alias("fin_de_trimestre_predite"))
             .orderBy(F.desc("proba_decollecte")))
    radar.write.format(FORMAT).mode("overwrite").saveAsTable(RADAR)
    return spark.table(RADAR).orderBy(F.desc("proba_decollecte"))


radar = scorer(modele_final)
radar.show(truncate=False)

# COMMAND ----------

(test_pred.select("date", "categorie", F.col("cible").cast("int").alias("cible"),
                  F.round("proba", 4).alias("proba"), F.col("pred").cast("int").alias("prediction"),
                  F.round("taux_flux_pct", 3).alias("taux_flux_pct"))
 .orderBy("date", "categorie")
 .write.format(FORMAT).mode("overwrite").saveAsTable(BACKTEST))

spark.table(RADAR).toPandas().to_csv(EXPORT / "radar.csv", index=False)
spark.table(BACKTEST).toPandas().to_csv(EXPORT / "backtest.csv", index=False)
tab_test.to_csv(EXPORT / "metriques_test.csv", index=False)
tab_valid.to_csv(EXPORT / "metriques_validation.csv", index=False)
print("Exports ecrits dans", EXPORT)

try:
    modele_final.write().overwrite().save(str(BASE / "modele_final"))
    print("Modele sauvegarde dans", BASE / "modele_final")
except Exception as e:
    print("Sauvegarde du modele impossible ici (", type(e).__name__, ") : le modele reste en memoire.")
