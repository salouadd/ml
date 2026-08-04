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


# =============================================================================
# Fonctions utilitaires pour adapter les datasets publics
# =============================================================================


def adapter_nsl_kdd(chemin_csv: str) -> pd.DataFrame:
    """
    Adapte le dataset NSL-KDD au format attendu par le pipeline.

    Le NSL-KDD a un format spécifique avec 41 features + label.
    Cette fonction mappe les colonnes pertinentes vers notre schéma.

    Colonnes NSL-KDD utilisées :
    - duration, src_bytes, dst_bytes → packet_size (agrégé)
    - protocol_type → protocol
    - service → signature_id (approximation)
    - flag → converti en features numériques
    - attack_type → label (normal vs attaque)

    Args:
        chemin_csv: Chemin vers le fichier CSV NSL-KDD

    Returns:
        DataFrame adapté au format du pipeline
    """
    # Noms des colonnes NSL-KDD (le CSV n'a pas de header)
    colonnes_nsl_kdd = [
        "duration", "protocol_type", "service", "flag", "src_bytes",
        "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
        "num_failed_logins", "logged_in", "num_compromised", "root_shell",
        "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login",
        "is_guest_login", "count", "srv_count", "serror_rate",
        "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
        "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
        "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate", "label", "difficulty_level",
    ]

    df = pd.read_csv(chemin_csv, names=colonnes_nsl_kdd, header=None)

    logger.info("Chargement NSL-KDD — %d lignes", len(df))

    # --- Mapping vers notre format ---
    df_adapte = pd.DataFrame()

    # Protocole
    df_adapte["protocol"] = df["protocol_type"].str.upper()

    # Signature ID (on utilise le service comme proxy)
    df_adapte["signature_id"] = df["service"]

    # Taille des paquets (somme src + dst bytes)
    df_adapte["packet_size"] = df["src_bytes"] + df["dst_bytes"]

    # Ports (non disponibles directement dans NSL-KDD)
    # On utilise le service pour déduire le port destination courant
    service_port_map = {
        "http": 80, "https": 443, "ftp": 21, "ssh": 22,
        "telnet": 23, "smtp": 25, "dns": 53, "pop3": 110,
        "imap": 143, "snmp": 161, "ldap": 389, "ntp": 123,
    }
    df_adapte["dest_port"] = (
        df["service"].map(service_port_map).fillna(0).astype(int)
    )
    df_adapte["src_port"] = np.random.randint(1024, 65535, size=len(df))

    # Priorité (basée sur le type d'attaque — heuristique)
    df_adapte["priority"] = 3  # Priorité par défaut

    # Features temporelles (simulées car NSL-KDD n'a pas de timestamp)
    df_adapte["hour_of_day"] = np.random.randint(0, 24, size=len(df))
    df_adapte["day_of_week"] = np.random.randint(0, 7, size=len(df))

    # Features de fréquence (depuis les features NSL-KDD existantes)
    df_adapte["src_ip_frequency"] = df["count"]
    df_adapte["dest_port_frequency"] = df["srv_count"]
    df_adapte["alert_rate_per_minute"] = df["count"] / df["duration"].clip(lower=1)
    df_adapte["unique_dest_count"] = df["dst_host_count"]

    # IP privée (simulée)
    df_adapte["is_private_ip"] = 0

    # Différence de ports
    df_adapte["port_diff"] = abs(df_adapte["src_port"] - df_adapte["dest_port"])

    # Label : normal → 0, attaque → 1
    df_adapte["label"] = (df["label"].str.strip() != "normal").astype(int)

    logger.info(
        "NSL-KDD adapté — %d lignes, %d features",
        len(df_adapte),
        len(df_adapte.columns) - 1,
    )
    return df_adapte


def adapter_cicids2017(chemin_csv: str) -> pd.DataFrame:
    """
    Adapte le dataset CICIDS2017 au format attendu par le pipeline.

    CICIDS2017 a ~80 features avec des noms plus proches du trafic réseau
    réel, ce qui facilite le mapping.

    Args:
        chemin_csv: Chemin vers le fichier CSV CICIDS2017

    Returns:
        DataFrame adapté au format du pipeline
    """
    df = pd.read_csv(chemin_csv, encoding="utf-8", low_memory=False)

    # Nettoyage des noms de colonnes (espaces en trop fréquents dans CICIDS)
    df.columns = df.columns.str.strip()

    logger.info("Chargement CICIDS2017 — %d lignes", len(df))

    # --- Mapping vers notre format ---
    df_adapte = pd.DataFrame()

    # Colonnes réseau directes
    df_adapte["src_port"] = pd.to_numeric(
        df.get("Source Port", df.get("Src Port", 0)), errors="coerce"
    ).fillna(0)

    df_adapte["dest_port"] = pd.to_numeric(
        df.get("Destination Port", df.get("Dst Port", 0)), errors="coerce"
    ).fillna(0)

    df_adapte["protocol"] = df.get("Protocol", "0").astype(str)
    # Mapping numérique → nom de protocole
    proto_map = {"6": "TCP", "17": "UDP", "1": "ICMP"}
    df_adapte["protocol"] = df_adapte["protocol"].map(proto_map).fillna("OTHER")

    # Taille des paquets
    df_adapte["packet_size"] = pd.to_numeric(
        df.get("Total Length of Fwd Packets",
               df.get("TotalLength of Fwd Packets", 0)),
        errors="coerce",
    ).fillna(0)

    # Signature ID (simulé depuis le label d'attaque)
    label_col = df.get("Label", df.get("label", pd.Series(["BENIGN"] * len(df))))
    df_adapte["signature_id"] = label_col.astype(str)

    # Priorité
    df_adapte["priority"] = 3

    # Features temporelles
    if "Timestamp" in df.columns:
        ts = pd.to_datetime(df["Timestamp"], errors="coerce")
        df_adapte["hour_of_day"] = ts.dt.hour.fillna(12).astype(int)
        df_adapte["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(int)
    else:
        df_adapte["hour_of_day"] = 12
        df_adapte["day_of_week"] = 0

    # Features de fréquence
    df_adapte["src_ip_frequency"] = pd.to_numeric(
        df.get("Flow Packets/s", 0), errors="coerce"
    ).fillna(0)

    df_adapte["dest_port_frequency"] = pd.to_numeric(
        df.get("Flow Bytes/s", 0), errors="coerce"
    ).fillna(0)

    flow_duration = pd.to_numeric(
        df.get("Flow Duration", 1), errors="coerce"
    ).fillna(1).clip(lower=1)
    df_adapte["alert_rate_per_minute"] = (
        pd.to_numeric(df.get("Total Fwd Packets", 0), errors="coerce").fillna(0)
        / (flow_duration / 60_000_000)
    ).clip(upper=10000)

    df_adapte["unique_dest_count"] = pd.to_numeric(
        df.get("Subflow Fwd Packets", 1), errors="coerce"
    ).fillna(1)

    # IP privée
    df_adapte["is_private_ip"] = 0

    # Différence de ports
    df_adapte["port_diff"] = abs(df_adapte["src_port"] - df_adapte["dest_port"])

    # Label : BENIGN → 0, tout le reste → 1
    df_adapte["label"] = (
        label_col.str.strip().str.upper() != "BENIGN"
    ).astype(int)

    # Nettoyage des valeurs infinies
    df_adapte = df_adapte.replace([np.inf, -np.inf], 0)

    logger.info(
        "CICIDS2017 adapté — %d lignes, %d features",
        len(df_adapte),
        len(df_adapte.columns) - 1,
    )
    return df_adapte
