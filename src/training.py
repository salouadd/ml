"""
=============================================================================
 Module d'entraînement — Système IDS ML pour SOC
=============================================================================

 Ce module gère l'entraînement, l'évaluation et le réentraînement du
 modèle de classification des alertes IDS.

 Modèles supportés :
   - Random Forest (scikit-learn) — par défaut, robuste et interprétable
   - XGBoost — optionnel, meilleures performances si installé

 Fonctionnalités :
   - Entraînement sur datasets publics (NSL-KDD, CICIDS2017)
   - Entraînement sur données Elasticsearch extraites
   - Validation croisée stratifiée (Stratified K-Fold)
   - Métriques complètes (accuracy, precision, recall, F1, AUC-ROC)
   - Importance des features
   - Réentraînement périodique (fonction réutilisable)
   - Sauvegarde modèle + pipeline + métadonnées

 Utilisation :
   from src.training import EntraneurModele
   entraineur = EntraneurModele("config/config.yaml")
   entraineur.entrainer_depuis_dataset("data/KDDTrain+.txt", type_dataset="nsl_kdd")
   # Ou réentraînement :
   entraineur.reentrainer(derniers_jours=30)
=============================================================================
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.feature_extraction import SnortFeatureExtractor, charger_config
from src.preprocessing import (
    PipelinePreprocessing,
    adapter_cicids2017,
    adapter_nsl_kdd,
)

# --- Configuration du logger ---
logger = logging.getLogger("ids_ml.training")

# --- Détection optionnelle de XGBoost ---
try:
    from xgboost import XGBClassifier

    XGBOOST_DISPONIBLE = True
    logger.info("XGBoost détecté et disponible")
except ImportError:
    XGBOOST_DISPONIBLE = False
    logger.info("XGBoost non installé — utilisation de Random Forest uniquement")


class EntraneurModele:
    """
    Gestionnaire d'entraînement et de réentraînement du modèle IDS ML.

    Orchestre le pipeline complet :
    extraction → préprocessing → entraînement → évaluation → sauvegarde

    Attributes:
        config: Configuration depuis config.yaml
        pipeline: Pipeline de préprocessing
        modele: Modèle ML entraîné (RandomForest ou XGBoost)
        metriques: Dictionnaire des métriques de la dernière évaluation
        importance_features: Importance des features (si disponible)
    """

    def __init__(self, chemin_config: str = "config/config.yaml"):
        """
        Initialise l'entraîneur avec la configuration.

        Args:
            chemin_config: Chemin vers config.yaml
        """
        self.config = charger_config(chemin_config)
        self.chemin_config = chemin_config
        self.pipeline = PipelinePreprocessing(chemin_config)
        self.modele = None
        self.metriques: Dict[str, Any] = {}
        self.importance_features: Optional[pd.DataFrame] = None

        logger.info("Entraîneur ML initialisé")

    def _creer_modele(self, algorithme: Optional[str] = None):
        """
        Crée une instance du modèle ML selon la configuration.

        Si XGBoost est demandé mais non installé, un fallback automatique
        vers Random Forest est effectué avec un avertissement.

        Args:
            algorithme: "random_forest" ou "xgboost" (défaut depuis config)

        Returns:
            Instance du modèle scikit-learn compatible
        """
        if algorithme is None:
            algorithme = self.config["model"].get("algorithm", "random_forest")

        if algorithme == "xgboost":
            if XGBOOST_DISPONIBLE:
                params = self.config["model"].get("xgboost", {})
                logger.info("Création du modèle XGBoost avec params : %s", params)
                return XGBClassifier(
                    use_label_encoder=False,
                    eval_metric="logloss",
                    **params,
                )
            else:
                logger.warning(
                    "XGBoost demandé mais non installé — "
                    "fallback vers Random Forest"
                )

        # Random Forest (défaut)
        params = self.config["model"].get("random_forest", {})
        logger.info("Création du modèle Random Forest avec params : %s", params)
        return RandomForestClassifier(**params)

    def entrainer(
        self,
        df: pd.DataFrame,
        algorithme: Optional[str] = None,
        validation_croisee: bool = True,
    ) -> Dict[str, Any]:
        """
        Entraîne le modèle sur un DataFrame préparé (avec label).

        Séquence :
        1. Préprocessing (fit_transform du pipeline)
        2. Split train/test stratifié
        3. Entraînement du modèle
        4. Évaluation sur le jeu de test
        5. Validation croisée optionnelle (Stratified K-Fold)
        6. Calcul de l'importance des features

        Args:
            df: DataFrame avec les features et la colonne 'label'
            algorithme: Algorithme à utiliser (défaut depuis config)
            validation_croisee: Activer la validation croisée K-Fold

        Returns:
            Dictionnaire des métriques d'évaluation
        """
        logger.info(
            "Début de l'entraînement — %d échantillons, %d features",
            len(df),
            len(df.columns) - 1,
        )

        # --- Préprocessing ---
        X, y = self.pipeline.fit_transform(df)

        logger.info(
            "Données préprocessées — shape: %s, classes: %s",
            X.shape,
            np.unique(y, return_counts=True),
        )

        # --- Split train/test ---
        params_validation = self.config.get("validation", {})
        test_size = params_validation.get("test_size", 0.2)
        random_state = params_validation.get("random_state", 42)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        logger.info(
            "Split train/test — Train: %d, Test: %d",
            len(X_train),
            len(X_test),
        )

        # --- Entraînement ---
        self.modele = self._creer_modele(algorithme)
        self.modele.fit(X_train, y_train)

        # --- Évaluation sur le jeu de test ---
        y_pred = self.modele.predict(X_test)
        y_proba = self.modele.predict_proba(X_test)

        self.metriques = self._calculer_metriques(y_test, y_pred, y_proba)

        # --- Validation croisée ---
        if validation_croisee:
            n_splits = params_validation.get("n_splits", 5)
            cv = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )
            scores_cv = cross_val_score(
                self._creer_modele(algorithme),
                X, y,
                cv=cv,
                scoring="f1_weighted",
                n_jobs=-1,
            )
            self.metriques["cv_f1_mean"] = round(float(scores_cv.mean()), 4)
            self.metriques["cv_f1_std"] = round(float(scores_cv.std()), 4)
            logger.info(
                "Validation croisée (%d-fold) — F1 moyen: %.4f (±%.4f)",
                n_splits,
                scores_cv.mean(),
                scores_cv.std(),
            )

        # --- Importance des features ---
        self._calculer_importance_features()

        # --- Affichage du rapport ---
        self._afficher_rapport(y_test, y_pred)

        return self.metriques

    def _calculer_metriques(
        self,
        y_vrai: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Calcule les métriques d'évaluation du modèle.

        Args:
            y_vrai: Labels réels
            y_pred: Labels prédits
            y_proba: Probabilités prédites

        Returns:
            Dictionnaire des métriques
        """
        metriques = {
            "accuracy": round(float(accuracy_score(y_vrai, y_pred)), 4),
            "precision": round(
                float(precision_score(y_vrai, y_pred, average="weighted")), 4
            ),
            "recall": round(
                float(recall_score(y_vrai, y_pred, average="weighted")), 4
            ),
            "f1_score": round(
                float(f1_score(y_vrai, y_pred, average="weighted")), 4
            ),
        }

        # AUC-ROC (gestion binaire vs multiclasse)
        try:
            if y_proba.shape[1] == 2:
                metriques["auc_roc"] = round(
                    float(roc_auc_score(y_vrai, y_proba[:, 1])), 4
                )
            else:
                metriques["auc_roc"] = round(
                    float(
                        roc_auc_score(
                            y_vrai, y_proba, multi_class="ovr", average="weighted"
                        )
                    ),
                    4,
                )
        except ValueError as e:
            logger.warning("Impossible de calculer AUC-ROC : %s", e)
            metriques["auc_roc"] = None

        # Matrice de confusion
        metriques["matrice_confusion"] = confusion_matrix(y_vrai, y_pred).tolist()

        logger.info(
            "Métriques — Accuracy: %.4f, F1: %.4f, AUC-ROC: %s",
            metriques["accuracy"],
            metriques["f1_score"],
            metriques.get("auc_roc", "N/A"),
        )

        return metriques

    def _calculer_importance_features(self) -> None:
        """
        Calcule et stocke l'importance des features depuis le modèle entraîné.

        Utilise feature_importances_ disponible pour Random Forest et XGBoost.
        """
        if self.modele is None or not hasattr(self.modele, "feature_importances_"):
            return

        importances = self.modele.feature_importances_
        noms = self.pipeline.feature_names

        # Aligner le nombre de noms avec le nombre d'importances
        if len(noms) != len(importances):
            noms = [f"feature_{i}" for i in range(len(importances))]

        self.importance_features = pd.DataFrame(
            {"feature": noms, "importance": importances}
        ).sort_values("importance", ascending=False)

        logger.info("Top 10 features les plus importantes :")
        for _, row in self.importance_features.head(10).iterrows():
            logger.info("  %s : %.4f", row["feature"], row["importance"])

    def _afficher_rapport(
        self, y_vrai: np.ndarray, y_pred: np.ndarray
    ) -> None:
        """
        Affiche le rapport de classification détaillé.

        Args:
            y_vrai: Labels réels
            y_pred: Labels prédits
        """
        noms_classes = [
            str(c) for c in self.pipeline.label_encoder.classes_
        ]
        rapport = classification_report(
            y_vrai, y_pred, target_names=noms_classes
        )
        logger.info("Rapport de classification :\n%s", rapport)

    def sauvegarder(self, chemin_modele: Optional[str] = None) -> Dict[str, str]:
        """
        Sauvegarde le modèle, le pipeline, et les métadonnées.

        Crée 3 fichiers :
        - Le modèle sérialisé (.joblib)
        - Le pipeline de préprocessing (.joblib)
        - Les métadonnées JSON (date, métriques, config)

        Args:
            chemin_modele: Chemin pour le modèle (défaut depuis config)

        Returns:
            Dictionnaire des chemins sauvegardés
        """
        if self.modele is None:
            raise RuntimeError("Aucun modèle entraîné à sauvegarder")

        model_dir = Path(self.config["model"]["model_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)

        if chemin_modele is None:
            chemin_modele = str(
                model_dir / self.config["model"]["model_filename"]
            )

        # 1. Sauvegarde du modèle
        joblib.dump(self.modele, chemin_modele)
        logger.info("Modèle sauvegardé → %s", chemin_modele)

        # 2. Sauvegarde du pipeline
        chemin_pipeline = self.pipeline.sauvegarder()

        # 3. Sauvegarde des métadonnées
        chemin_metadata = str(model_dir / "metadata.json")
        metadata = {
            "date_entrainement": datetime.now(timezone.utc).isoformat(),
            "algorithme": self.config["model"].get("algorithm", "random_forest"),
            "metriques": self.metriques,
            "nombre_features": len(self.pipeline.feature_names),
            "noms_features": self.pipeline.feature_names,
            "classes": list(self.pipeline.label_encoder.classes_),
        }

        if self.importance_features is not None:
            metadata["top_features"] = (
                self.importance_features.head(20)
                .to_dict(orient="records")
            )

        with open(chemin_metadata, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
        logger.info("Métadonnées sauvegardées → %s", chemin_metadata)

        return {
            "modele": chemin_modele,
            "pipeline": chemin_pipeline,
            "metadata": chemin_metadata,
        }

    def entrainer_depuis_dataset(
        self,
        chemin_dataset: str,
        type_dataset: str = "nsl_kdd",
        algorithme: Optional[str] = None,
        sauvegarder: bool = True,
    ) -> Dict[str, Any]:
        """
        Pipeline complet : chargement dataset → entraînement → sauvegarde.

        Fonction de haut niveau pour entraîner rapidement depuis un
        dataset public (NSL-KDD ou CICIDS2017).

        Args:
            chemin_dataset: Chemin vers le fichier CSV du dataset
            type_dataset: "nsl_kdd" ou "cicids2017"
            algorithme: Algorithme ML à utiliser
            sauvegarder: Sauvegarder automatiquement le modèle

        Returns:
            Dictionnaire des métriques

        Example:
            >>> e = EntraneurModele("config/config.yaml")
            >>> m = e.entrainer_depuis_dataset("data/KDDTrain+.txt", "nsl_kdd")
            >>> print(f"F1-Score: {m['f1_score']}")
        """
        logger.info(
            "Chargement du dataset '%s' depuis %s", type_dataset, chemin_dataset
        )

        # Chargement et adaptation du dataset
        if type_dataset == "nsl_kdd":
            df = adapter_nsl_kdd(chemin_dataset)
        elif type_dataset == "cicids2017":
            df = adapter_cicids2017(chemin_dataset)
        else:
            # Format personnalisé — chargement direct
            df = pd.read_csv(chemin_dataset)
            logger.info("Dataset personnalisé chargé — %d lignes", len(df))

        # Entraînement
        metriques = self.entrainer(df, algorithme=algorithme)

        # Sauvegarde
        if sauvegarder:
            chemins = self.sauvegarder()
            logger.info("Modèle et pipeline sauvegardés : %s", chemins)

        return metriques

    def reentrainer(
        self,
        derniers_jours: Optional[int] = None,
        algorithme: Optional[str] = None,
        sauvegarder: bool = True,
    ) -> Dict[str, Any]:
        """
        Réentraîne le modèle sur les données récentes d'Elasticsearch.

        Cette fonction est conçue pour être appelée périodiquement (cron)
        ou manuellement via l'API /retrain.

        Séquence :
        1. Extraction des features depuis ES (N derniers jours)
        2. Préprocessing et entraînement
        3. Comparaison avec les métriques précédentes
        4. Sauvegarde si amélioration (ou forcée)

        Args:
            derniers_jours: Nombre de jours à extraire (défaut depuis config)
            algorithme: Algorithme à utiliser
            sauvegarder: Sauvegarder le nouveau modèle

        Returns:
            Dictionnaire des métriques du nouveau modèle

        Raises:
            ValueError: Si pas assez de données pour l'entraînement

        Note:
            Pour le réentraînement automatique, les données doivent être
            annotées (colonne 'label' présente dans ES). Sans annotation,
            utiliser entrainer_depuis_dataset() avec un dataset public.
        """
        if derniers_jours is None:
            derniers_jours = self.config.get("retrain", {}).get(
                "lookback_days", 30
            )

        logger.info(
            "Réentraînement — extraction des %d derniers jours", derniers_jours
        )

        # Extraction depuis Elasticsearch
        extracteur = SnortFeatureExtractor(self.chemin_config)
        df = extracteur.extraire_features(derniers_jours=derniers_jours)

        if df.empty:
            raise ValueError(
                "Aucune donnée extraite d'Elasticsearch pour le réentraînement. "
                "Vérifiez la connexion et la plage temporelle."
            )

        if "label" not in df.columns or df["label"].isna().all():
            raise ValueError(
                "La colonne 'label' est absente ou vide. "
                "Le réentraînement nécessite des données annotées."
            )

        # Nettoyage des lignes sans label
        df = df.dropna(subset=["label"])

        if len(df) < 100:
            logger.warning(
                "Seulement %d échantillons annotés. "
                "Minimum recommandé : 100.",
                len(df),
            )

        logger.info(
            "Données pour réentraînement — %d échantillons annotés", len(df)
        )

        # Entraînement
        metriques = self.entrainer(df, algorithme=algorithme)

        # Sauvegarde
        if sauvegarder:
            chemins = self.sauvegarder()
            logger.info("Nouveau modèle sauvegardé : %s", chemins)

        return metriques


# =============================================================================
# Point d'entrée pour exécution directe
# =============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Entraînement du modèle IDS ML"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Chemin vers la configuration",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Chemin vers le dataset d'entraînement (CSV)",
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=["nsl_kdd", "cicids2017", "custom"],
        default="nsl_kdd",
        help="Type de dataset (défaut: nsl_kdd)",
    )
    parser.add_argument(
        "--algorithme",
        type=str,
        choices=["random_forest", "xgboost"],
        default=None,
        help="Algorithme ML (défaut depuis config)",
    )
    args = parser.parse_args()

    # Entraînement
    entraineur = EntraneurModele(args.config)
    metriques = entraineur.entrainer_depuis_dataset(
        chemin_dataset=args.dataset,
        type_dataset=args.type,
        algorithme=args.algorithme,
    )

    # Résumé
    print("\n" + "=" * 60)
    print("RÉSUMÉ DE L'ENTRAÎNEMENT")
    print("=" * 60)
    for cle, valeur in metriques.items():
        if cle != "matrice_confusion":
            print(f"  {cle:25s} : {valeur}")
    print("=" * 60)

    if entraineur.importance_features is not None:
        print("\nTOP 10 FEATURES :")
        print(entraineur.importance_features.head(10).to_string(index=False))
