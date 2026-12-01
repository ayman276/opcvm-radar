# Databricks notebook source
# MAGIC %md
# MAGIC # OPCVM Radar - 01. Flux simule, Bronze et Silver
# MAGIC Chaque semaine arrive sous forme d'un petit fichier CSV, lu par **Structured Streaming**
# MAGIC puis prepare avec **Spark SQL**.
# MAGIC
# MAGIC Avant de lancer : executer la cellule de configuration, puis deposer `opcvm_hebdo.csv`
# MAGIC dans le volume `workspace.default.opcvm`.

# COMMAND ----------

import os
import shutil
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.appName("opcvm-radar").getOrCreate()
SUR_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ

if SUR_DATABRICKS:
    spark.sql("CREATE VOLUME IF NOT EXISTS workspace.default.opcvm")
    BASE = Path("/Volumes/workspace/default/opcvm")
    SOURCE = BASE / "opcvm_hebdo.csv"
    FORMAT, PREFIXE = "delta", "workspace.default."
else:
    # Execution hors Databricks (Linux, macOS ou WSL)
    BASE = Path(os.environ.get("OPCVM_BASE", "data/spark")).resolve()
    SOURCE = Path(os.environ.get("OPCVM_CSV", "data/opcvm_hebdo.csv"))
    FORMAT, PREFIXE = "parquet", ""

FLUX, CHECKPOINT = BASE / "flux", BASE / "checkpoint_bronze"
BRONZE, SILVER = f"{PREFIXE}opcvm_bronze", f"{PREFIXE}opcvm_silver"

SCHEMA = """date DATE, categorie STRING, nb_opcvm INT, actif_net DOUBLE,
variation_hebdo_pct DOUBLE, indice DOUBLE, souscriptions DOUBLE, rachats DOUBLE,
flux_net DOUBLE, source_date STRING, fichier_source STRING"""

# COMMAND ----------

# MAGIC %md ## Fonctions : publication, ingestion, preparation

# COMMAND ----------

def reinitialiser():
    """Repart de zero (utile avant la demonstration)."""
    for table in (BRONZE, SILVER):
        spark.sql(f"DROP TABLE IF EXISTS {table}")
    for dossier in (FLUX, CHECKPOINT):
        shutil.rmtree(dossier, ignore_errors=True)
    FLUX.mkdir(parents=True, exist_ok=True)


def publier(nb_semaines):
    """Simule l'arrivee des prochaines semaines : un fichier CSV par semaine."""
    FLUX.mkdir(parents=True, exist_ok=True)
    donnees = pd.read_csv(SOURCE, dtype=str)
    nouvelles = [(d, g) for d, g in donnees.groupby("date")
                 if not (FLUX / f"semaine_{d}.csv").exists()][:nb_semaines]
    for date, groupe in nouvelles:
        groupe.to_csv(FLUX / f"semaine_{date}.csv", index=False)
    print(f"{len(nouvelles)} semaine(s) publiee(s)")


def ingerer():
    """Structured Streaming : ajoute a Bronze uniquement les fichiers jamais lus."""
    flux = (spark.readStream
            .schema(SCHEMA)
            .option("header", True)
            .option("enforceSchema", False)   # verifie les noms de colonnes
            .option("mode", "FAILFAST")
            .option("maxFilesPerTrigger", 1)  # un micro-lot = une semaine
            .csv(str(FLUX))
            .select("*", F.col("_metadata.file_name").alias("fichier_flux"),
                    F.current_timestamp().alias("recu_le")))
    requete = (flux.writeStream
               .format(FORMAT)
               .outputMode("append")
               .option("checkpointLocation", str(CHECKPOINT))
               .trigger(availableNow=True)
               .toTable(BRONZE))
    requete.awaitTermination()
    print(f"Bronze : {spark.table(BRONZE).count()} lignes")


def preparer_silver():
    """Spark SQL : dedoublonne, filtre et ajoute les variables derivees."""
    silver = spark.sql(f"""
        WITH classe AS (
            SELECT *, ROW_NUMBER() OVER (
                       PARTITION BY date, categorie ORDER BY recu_le DESC) AS rang
            FROM {BRONZE}
            WHERE date IS NOT NULL AND actif_net > 0
              AND souscriptions >= 0 AND rachats >= 0
        )
        SELECT date, categorie, nb_opcvm, actif_net, variation_hebdo_pct, indice,
               souscriptions, rachats,
               souscriptions - rachats                     AS flux_net,
               100 * (souscriptions - rachats) / actif_net AS taux_flux_pct,
               CAST(souscriptions < rachats AS INT)        AS decollecte,
               MONTH(date)                                 AS mois,
               CAST(MONTH(date) <> MONTH(DATE_ADD(date, 7)) AS INT) AS fin_de_mois,
               CAST(QUARTER(date) <> QUARTER(DATE_ADD(date, 7)) AS INT) AS fin_de_trimestre
        FROM classe
        WHERE rang = 1
    """)
    silver.write.format(FORMAT).mode("overwrite").saveAsTable(SILVER)
    print(f"Silver : {spark.table(SILVER).count()} lignes")

# COMMAND ----------

# MAGIC %md ## 1. Chargement de l'historique

# COMMAND ----------

reinitialiser()
publier(190)
ingerer()
preparer_silver()

# COMMAND ----------

# MAGIC %md ## 2. Demonstration : une nouvelle semaine arrive
# MAGIC Relancer cette cellule pendant la soutenance.

# COMMAND ----------

publier(1)
ingerer()
preparer_silver()

# COMMAND ----------

# MAGIC %md ## 3. Requetes decisionnelles

# COMMAND ----------

spark.sql(f"""
    SELECT categorie,
           COUNT(*)                                 AS semaines,
           ROUND(100 * AVG(decollecte), 1)          AS part_decollecte_pct,
           ROUND(SUM(flux_net) / 1e9, 2)            AS flux_net_cumule_mrd,
           ROUND(MIN(taux_flux_pct), 2)             AS pire_semaine_pct
    FROM {SILVER}
    GROUP BY categorie
    ORDER BY part_decollecte_pct DESC
""").show(truncate=False)

spark.sql(f"""
    SELECT categorie, fin_de_trimestre,
           ROUND(100 * AVG(decollecte), 1) AS part_decollecte_pct,
           ROUND(AVG(taux_flux_pct), 2)    AS taux_flux_moyen_pct,
           COUNT(*)                        AS observations
    FROM {SILVER}
    GROUP BY categorie, fin_de_trimestre
    ORDER BY categorie, fin_de_trimestre
""").show(20, truncate=False)
