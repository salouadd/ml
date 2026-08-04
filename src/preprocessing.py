"""
=============================================================================
 Pipeline de préprocessing — Système IDS ML pour SOC
=============================================================================

 Ce module construit un pipeline scikit-learn réutilisable pour
 transformer les features brutes en données exploitables par le modèle ML.

 Transformations appliquées :
   - Encodage des variables catégorielles (OneHotEncoder, fréquence-encoding)
   - Normalisation des variables numériques (StandardScaler)
   - Gestion des valeurs manquantes
   - Sérialisation du pipeline pour réutilisation à l'inférence

 Le pipeline est conçu pour être :
   - Fittable une seule fois sur les données d'entraînement
   - Sérialisé et rechargé pour l'inférence (cohérence garantie)
   - Compatible avec les données Elasticsearch ET les datasets publics

 Utilisation :
   from src.preprocessing import PipelinePreprocessing
   pipeline = PipelinePreprocessing("config/config.yaml")
   X_train, y_train = pipeline.fit_transform(df_train)
   X_test = pipeline.transform(df_test)
   pipeline.sauvegarder("models/preprocessing_pipeline.joblib")
=============================================================================
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    StandardScaler,
)

from src.feature_extraction import charger_config

# --- Configuration du logger ---
logger = logging.getLogger("ids_ml.preprocessing")


# =============================================================================
# Constantes : features communes utilisées par le modèle
# =============================================================================

# Features numériques à normaliser
FEATURES_NUMERIQUES = [
    "src_port",
    "dest_port",
    "packet_size",
    "priority",
    "hour_of_day",
    "day_of_week",
    "src_ip_frequency",
    "dest_port_frequency",
    "alert_rate_per_minute",
    "unique_dest_count",
    "port_diff",
]

# Features catégorielles à faible cardinalité (OneHot)
FEATURES_CATEGORIELLES_ONEHOT = [
    "protocol",
]

# Features catégorielles à haute cardinalité (fréquence-encoding)
FEATURES_CATEGORIELLES_FREQ = [
    "signature_id",
]

# Features booléennes (déjà encodées 0/1)
FEATURES_BOOLEENNES = [
    "is_private_ip",
]

# Colonne cible (label)
COLONNE_LABEL = "label"


class PipelinePreprocessing:
    """
    Pipeline de préprocessing scikit-learn pour le système IDS ML.

    Gère l'encodage, la normalisation, et la sérialisation du pipeline
    pour garantir la cohérence entre entraînement et inférence.

    Attributes:
        config: Configuration chargée depuis config.yaml
        pipeline: Pipeline scikit-learn (ColumnTransformer)
        label_encoder: Encodeur pour la colonne cible
        freq_encoders: Dictionnaire des encodages par fréquence
        feature_names: Liste ordonnée des noms de features après transformation
        est_fitte: Indique si le pipeline a été ajusté
    """

    def __init__(self, chemin_config: str = "config/config.yaml"):
        """
        Initialise le pipeline de préprocessing.

        Args:
            chemin_config: Chemin vers le fichier de configuration
        """
        self.config = charger_config(chemin_config)
        self.pipeline: Optional[ColumnTransformer] = None
        self.label_encoder = LabelEncoder()
        self.freq_encoders: dict = {}
        self.feature_names: List[str] = []
        self.est_fitte: bool = False

        logger.info("Pipeline de préprocessing initialisé")

    def _construire_pipeline(self) -> ColumnTransformer:
        """
        Construit le ColumnTransformer avec les sous-pipelines appropriés.

        Architecture du pipeline :
        ┌─────────────────────────────────────────┐
        │           ColumnTransformer             │
        │  ┌──────────┐ ┌──────────┐ ┌─────────┐ │
        │  │ Numériq. │ │ OneHot   │ │ Bool.   │ │
        │  │ Imputer  │ │ Imputer  │ │ (pass)  │ │
        │  │ Scaler   │ │ Encoder  │ │         │ │
        │  └──────────┘ └──────────┘ └─────────┘ │
        └─────────────────────────────────────────┘

        Returns:
            ColumnTransformer configuré
        """
        # Sous-pipeline pour les features numériques
        # SimpleImputer gère les NaN, StandardScaler normalise (μ=0, σ=1)
        pipeline_numerique = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        # Sous-pipeline pour les features catégorielles (faible cardinalité)
        # OneHotEncoder crée des colonnes binaires pour chaque catégorie
        pipeline_categoriel = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="constant", fill_value="unknown"),
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",  # Ignore catégories inconnues
                        sparse_output=False,       # Dense pour compatibilité
                    ),
                ),
            ]
        )

        # Construction du ColumnTransformer
        transformateurs = [
            ("num", pipeline_numerique, FEATURES_NUMERIQUES),
            ("cat", pipeline_categoriel, FEATURES_CATEGORIELLES_ONEHOT),
            ("bool", "passthrough", FEATURES_BOOLEENNES),
        ]

        return ColumnTransformer(
            transformers=transformateurs,
            remainder="drop",  # Ignorer les colonnes non spécifiées
        )

    def _appliquer_frequence_encoding(
        self, df: pd.DataFrame, fit: bool = True
    ) -> pd.DataFrame:
        """
        Applique le fréquence-encoding aux features catégorielles à haute
        cardinalité (ex: signature_id).

        Le fréquence-encoding remplace chaque catégorie par sa fréquence
        relative dans le dataset. Avantages :
        - Pas d'explosion dimensionnelle (contrairement à OneHot)
        - Préserve l'information de fréquence (signatures rares = suspectes)

        Args:
            df: DataFrame à transformer
            fit: Si True, calcule les fréquences. Si False, utilise les
                 fréquences déjà calculées (inférence)

        Returns:
            DataFrame avec les colonnes encodées par fréquence
        """
        df = df.copy()

        for col in FEATURES_CATEGORIELLES_FREQ:
            if col not in df.columns:
                logger.warning(
                    "Colonne '%s' absente — fréquence-encoding ignoré", col
                )
                df[f"{col}_freq"] = 0.0
                continue

            if fit:
                # Calcul des fréquences relatives (fit)
                freq_map = df[col].value_counts(normalize=True).to_dict()
                self.freq_encoders[col] = freq_map
                logger.info(
                    "Fréquence-encoding '%s' — %d catégories", col, len(freq_map)
                )
            else:
                freq_map = self.freq_encoders.get(col, {})

            # Application du mapping
            # Les catégories inconnues reçoivent une fréquence de 0
            # (événement rare = potentiellement suspect)
            df[f"{col}_freq"] = df[col].map(freq_map).fillna(0.0)

            # Suppression de la colonne originale
            df = df.drop(columns=[col])

        return df

    def _preparer_colonnes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prépare le DataFrame en s'assurant que toutes les colonnes requises
        existent et ont le bon type.

        Gère les cas où certaines features sont absentes (données de test,
        alertes uniques) en les créant avec des valeurs par défaut.

        Args:
            df: DataFrame à préparer

        Returns:
            DataFrame avec toutes les colonnes nécessaires
        """
        df = df.copy()

        # S'assurer que les features numériques existent et sont numériques
        for col in FEATURES_NUMERIQUES:
            if col not in df.columns:
                logger.warning("Colonne numérique '%s' manquante — remplie à 0", col)
                df[col] = 0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # S'assurer que les features catégorielles existent
        for col in FEATURES_CATEGORIELLES_ONEHOT + FEATURES_CATEGORIELLES_FREQ:
            if col not in df.columns:
                logger.warning(
                    "Colonne catégorielle '%s' manquante — remplie à 'unknown'",
                    col,
                )
                df[col] = "unknown"
            df[col] = df[col].astype(str).fillna("unknown")

        # S'assurer que les features booléennes existent
        for col in FEATURES_BOOLEENNES:
            if col not in df.columns:
                logger.warning(
                    "Colonne booléenne '%s' manquante — remplie à 0", col
                )
                df[col] = 0
            df[col] = df[col].astype(int)

        return df

    def fit_transform(
        self, df: pd.DataFrame, colonne_label: str = COLONNE_LABEL
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Ajuste le pipeline sur les données d'entraînement et les transforme.

        Séquence :
        1. Préparation des colonnes
        2. Fréquence-encoding des catégorielles à haute cardinalité
        3. Fit + transform du ColumnTransformer (num + cat + bool)
        4. Encodage du label cible

        Args:
            df: DataFrame d'entraînement avec features et label
            colonne_label: Nom de la colonne contenant le label

        Returns:
            Tuple (X_transforme, y_encode) prêt pour l'entraînement

        Raises:
            ValueError: Si la colonne label est absente
        """
        if colonne_label not in df.columns:
            raise ValueError(
                f"Colonne label '{colonne_label}' absente du DataFrame. "
                f"Colonnes disponibles : {list(df.columns)}"
            )

        logger.info(
            "Fit + Transform — %d lignes, %d colonnes",
            len(df),
            len(df.columns),
        )

        # Séparation features / label
        y = df[colonne_label].copy()
        df_features = df.drop(columns=[colonne_label], errors="ignore")

        # Suppression des colonnes non pertinentes pour le ML
        colonnes_a_supprimer = [
            "timestamp", "src_ip", "dest_ip", "signature_msg", "src_subnet",
        ]
        df_features = df_features.drop(
            columns=[c for c in colonnes_a_supprimer if c in df_features.columns]
        )

        # Étape 1 : Préparation des colonnes
        df_features = self._preparer_colonnes(df_features)

        # Étape 2 : Fréquence-encoding (fit)
        df_features = self._appliquer_frequence_encoding(df_features, fit=True)

        # Ajouter la feature freq au pipeline numérique
        features_num_finales = FEATURES_NUMERIQUES.copy()
        for col in FEATURES_CATEGORIELLES_FREQ:
            features_num_finales.append(f"{col}_freq")

        # Stocker les colonnes numériques finales (avec freq)
        self._features_num_finales = features_num_finales

        # Étape 3 : Construction et fit du pipeline
        self.pipeline = self._construire_pipeline()
        # Mettre à jour le pipeline pour inclure les features freq
        self.pipeline.transformers[0] = (
            "num",
            self.pipeline.transformers[0][1],
            features_num_finales,
        )

        X_transforme = self.pipeline.fit_transform(df_features)

        # Étape 4 : Encodage du label
        y_encode = self.label_encoder.fit_transform(y.astype(str))

        # Sauvegarder les noms de features pour référence
        self.feature_names = self._obtenir_noms_features()

        self.est_fitte = True

        logger.info(
            "Pipeline fitté — %d features en sortie", X_transforme.shape[1]
        )
        logger.info("Classes label : %s", list(self.label_encoder.classes_))

        return X_transforme, y_encode

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transforme de nouvelles données avec le pipeline déjà ajusté.

        Utilisé pour :
        - Transformer le jeu de test
        - Transformer une alerte en temps réel (API /predict)

        Args:
            df: DataFrame avec les features brutes

        Returns:
            Array numpy transformé

        Raises:
            RuntimeError: Si le pipeline n'a pas été fitté
        """
        if not self.est_fitte or self.pipeline is None:
            raise RuntimeError(
                "Le pipeline n'a pas été fitté. "
                "Appelez fit_transform() d'abord ou chargez un pipeline sauvegardé."
            )

        # Suppression des colonnes non pertinentes
        df_features = df.copy()
        colonnes_a_supprimer = [
            "timestamp", "src_ip", "dest_ip", "signature_msg",
            "src_subnet", COLONNE_LABEL,
        ]
        df_features = df_features.drop(
            columns=[c for c in colonnes_a_supprimer if c in df_features.columns]
        )

        # Préparation et encodage
        df_features = self._preparer_colonnes(df_features)
        df_features = self._appliquer_frequence_encoding(df_features, fit=False)

        return self.pipeline.transform(df_features)

    def _obtenir_noms_features(self) -> List[str]:
        """
        Récupère les noms de features après transformation du ColumnTransformer.

        Returns:
            Liste des noms de features dans l'ordre de sortie
        """
        if self.pipeline is None:
            return []

        noms = []

        # Features numériques (conservent leur nom)
        noms.extend(self._features_num_finales)

        # Features catégorielles OneHot
        try:
            onehot = self.pipeline.named_transformers_["cat"].named_steps["onehot"]
            noms.extend(onehot.get_feature_names_out(FEATURES_CATEGORIELLES_ONEHOT))
        except (KeyError, AttributeError):
            pass

        # Features booléennes
        noms.extend(FEATURES_BOOLEENNES)

        return [str(n) for n in noms]

    def sauvegarder(self, chemin: Optional[str] = None) -> str:
        """
        Sérialise le pipeline complet avec joblib.

        Sauvegarde :
        - Le ColumnTransformer (scalers, encoders)
        - Le LabelEncoder du label cible
        - Les fréquence-encoders
        - Les noms de features

        Args:
            chemin: Chemin de sauvegarde (défaut depuis config)

        Returns:
            Chemin du fichier sauvegardé
        """
        if not self.est_fitte:
            raise RuntimeError("Le pipeline n'a pas été fitté — rien à sauvegarder")

        if chemin is None:
            model_dir = self.config["model"]["model_dir"]
            chemin = f"{model_dir}/{self.config['model']['pipeline_filename']}"

        chemin_path = Path(chemin)
        chemin_path.parent.mkdir(parents=True, exist_ok=True)

        # Objet sérialisé contenant tout le contexte de préprocessing
        donnees_pipeline = {
            "pipeline": self.pipeline,
            "label_encoder": self.label_encoder,
            "freq_encoders": self.freq_encoders,
            "feature_names": self.feature_names,
            "features_num_finales": self._features_num_finales,
        }

        joblib.dump(donnees_pipeline, chemin_path)
        logger.info("Pipeline sauvegardé dans %s", chemin_path)
        return str(chemin_path)

    def charger(self, chemin: Optional[str] = None) -> None:
        """
        Charge un pipeline sérialisé depuis un fichier joblib.

        Args:
            chemin: Chemin du fichier pipeline (défaut depuis config)

        Raises:
            FileNotFoundError: Si le fichier n'existe pas
        """
        if chemin is None:
            model_dir = self.config["model"]["model_dir"]
            chemin = f"{model_dir}/{self.config['model']['pipeline_filename']}"

        chemin_path = Path(chemin)
        if not chemin_path.exists():
            raise FileNotFoundError(
                f"Pipeline introuvable : {chemin_path}"
            )

        donnees_pipeline = joblib.load(chemin_path)

        self.pipeline = donnees_pipeline["pipeline"]
        self.label_encoder = donnees_pipeline["label_encoder"]
        self.freq_encoders = donnees_pipeline["freq_encoders"]
        self.feature_names = donnees_pipeline["feature_names"]
        self._features_num_finales = donnees_pipeline["features_num_finales"]
        self.est_fitte = True

        logger.info("Pipeline chargé depuis %s", chemin_path)


# Fin du fichier
