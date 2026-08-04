"""
=============================================================================
 Module d'extraction de features depuis Elasticsearch
 Système IDS ML pour SOC (pfSense + Snort + ELK + n8n)
=============================================================================

 Ce script extrait les alertes Snort indexées dans Elasticsearch et
 construit un DataFrame de features exploitables par le modèle ML.

 Features brutes extraites :
   - IP source/destination, ports, protocole
   - Signature Snort (SID + message), priorité
   - Taille des paquets, timestamp

 Features dérivées calculées :
   - Fréquence d'alertes par IP source (fenêtre glissante)
   - Fréquence par port destination
   - Taux d'alertes par minute
   - Nombre de destinations uniques par source
   - Heure du jour, jour de la semaine
   - Indicateur IP privée (RFC 1918)

 Utilisation :
   from src.feature_extraction import SnortFeatureExtractor
   extractor = SnortFeatureExtractor("config/config.yaml")
   df = extractor.extraire_features(derniers_jours=7)
   df.to_csv("data/features.csv", index=False)
=============================================================================
"""

import ipaddress
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml
from elasticsearch import Elasticsearch
from elasticsearch.helpers import scan

# --- Configuration du logger ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("ids_ml.feature_extraction")


def charger_config(chemin_config: str = "config/config.yaml") -> dict:
    """
    Charge la configuration YAML depuis le chemin spécifié.

    Args:
        chemin_config: Chemin vers le fichier config.yaml

    Returns:
        Dictionnaire de configuration

    Raises:
        FileNotFoundError: Si le fichier n'existe pas
    """
    chemin = Path(chemin_config)
    if not chemin.exists():
        raise FileNotFoundError(
            f"Fichier de configuration introuvable : {chemin_config}"
        )
    with open(chemin, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def est_ip_privee(ip: str) -> bool:
    """
    Vérifie si une adresse IP est privée selon la RFC 1918.

    Gère les cas d'IP invalides ou manquantes en retournant False.

    Args:
        ip: Adresse IP sous forme de chaîne

    Returns:
        True si l'IP est privée, False sinon
    """
    try:
        return ipaddress.ip_address(ip).is_private
    except (ValueError, TypeError):
        return False


def extraire_subnet(ip: str, masque: int = 24) -> str:
    """
    Extrait le sous-réseau d'une IP (par défaut /24).

    Utile pour le feature engineering : regrouper les IP par sous-réseau
    réduit la cardinalité tout en préservant l'information de localisation.

    Args:
        ip: Adresse IP sous forme de chaîne
        masque: Longueur du masque CIDR (défaut: 24)

    Returns:
        Sous-réseau en notation CIDR, ou "unknown" si IP invalide
    """
    try:
        reseau = ipaddress.ip_network(f"{ip}/{masque}", strict=False)
        return str(reseau.network_address)
    except (ValueError, TypeError):
        return "unknown"


class SnortFeatureExtractor:
    """
    Extracteur de features depuis les alertes Snort indexées dans Elasticsearch.

    Cette classe gère :
    - La connexion à Elasticsearch
    - L'extraction en masse via la Scroll API
    - Le calcul de features dérivées (fréquences, taux, temporelles)
    - L'export en DataFrame pandas

    Attributes:
        config: Configuration chargée depuis config.yaml
        es_config: Sous-configuration Elasticsearch
        field_map: Mapping des champs ES vers les noms internes
        features_config: Configuration du feature engineering
        es: Client Elasticsearch
    """

    def __init__(self, chemin_config: str = "config/config.yaml"):
        """
        Initialise l'extracteur avec la configuration.

        Args:
            chemin_config: Chemin vers le fichier de configuration YAML

        Raises:
            ConnectionError: Si Elasticsearch est inaccessible
        """
        self.config = charger_config(chemin_config)
        self.es_config = self.config["elasticsearch"]
        self.field_map = self.config["field_mapping"]
        self.features_config = self.config["features"]

        # --- Connexion Elasticsearch ---
        params_connexion = {
            "hosts": self.es_config["hosts"],
            "request_timeout": self.es_config.get("request_timeout", 30),
        }

        # Authentification optionnelle
        if "username" in self.es_config and "password" in self.es_config:
            params_connexion["http_auth"] = (
                self.es_config["username"],
                self.es_config["password"],
            )

        self.es = Elasticsearch(**params_connexion)

        # Vérification de la connexion
        if not self.es.ping():
            raise ConnectionError(
                f"Impossible de se connecter à Elasticsearch "
                f"({self.es_config['hosts']})"
            )
        logger.info(
            "Connexion Elasticsearch établie — %s", self.es_config["hosts"]
        )

    def _construire_requete(
        self,
        date_debut: Optional[datetime] = None,
        date_fin: Optional[datetime] = None,
        filtres_supplementaires: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """
        Construit la requête Elasticsearch avec filtres temporels.

        La requête utilise un bool/filter pour des performances optimales
        (pas de scoring nécessaire, on veut juste filtrer).

        Args:
            date_debut: Date de début de la plage (incluse)
            date_fin: Date de fin de la plage (incluse)
            filtres_supplementaires: Filtres ES additionnels (dict query DSL)

        Returns:
            Dictionnaire de requête Elasticsearch
        """
        filtres = []

        # Filtre temporel
        if date_debut or date_fin:
            filtre_temps = {"range": {self.field_map["timestamp"]: {}}}
            if date_debut:
                filtre_temps["range"][self.field_map["timestamp"]][
                    "gte"
                ] = date_debut.isoformat()
            if date_fin:
                filtre_temps["range"][self.field_map["timestamp"]][
                    "lte"
                ] = date_fin.isoformat()
            filtres.append(filtre_temps)

        # Filtres supplémentaires (ex: par protocole, par priorité)
        if filtres_supplementaires:
            filtres.append(filtres_supplementaires)

        # Construction de la requête finale
        if filtres:
            requete = {"query": {"bool": {"filter": filtres}}}
        else:
            requete = {"query": {"match_all": {}}}

        return requete

    def _extraire_champs_document(self, doc: dict) -> Dict[str, Any]:
        """
        Extrait les champs pertinents d'un document Elasticsearch.

        Mappe les noms de champs ES (configurables) vers les noms internes
        standardisés utilisés par le pipeline ML.

        Args:
            doc: Document Elasticsearch brut (_source)

        Returns:
            Dictionnaire avec les champs extraits et noms standardisés
        """
        source = doc.get("_source", {})

        return {
            "timestamp": source.get(self.field_map["timestamp"]),
            "src_ip": source.get(self.field_map["src_ip"]),
            "dest_ip": source.get(self.field_map["dest_ip"]),
            "src_port": source.get(self.field_map["src_port"]),
            "dest_port": source.get(self.field_map["dest_port"]),
            "protocol": source.get(self.field_map["protocol"], "unknown"),
            "signature_id": source.get(self.field_map["signature_id"]),
            "signature_msg": source.get(self.field_map["signature_msg"], ""),
            "priority": source.get(self.field_map["priority"], 3),
            "packet_size": source.get(self.field_map["packet_size"], 0),
            # Champ label optionnel (pour les données annotées)
            "label": source.get(self.field_map.get("label", "label")),
        }

    def extraire_donnees_brutes(
        self,
        date_debut: Optional[datetime] = None,
        date_fin: Optional[datetime] = None,
        derniers_jours: Optional[int] = None,
        filtres: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """
        Extrait les données brutes d'alertes Snort depuis Elasticsearch.

        Utilise la Scroll API pour gérer efficacement les grands volumes
        de données sans surcharger la mémoire d'ES.

        Args:
            date_debut: Date de début (prioritaire sur derniers_jours)
            date_fin: Date de fin (défaut: maintenant)
            derniers_jours: Nombre de jours à remonter depuis maintenant
            filtres: Filtres ES supplémentaires

        Returns:
            DataFrame pandas avec les données brutes extraites

        Raises:
            ValueError: Si aucune donnée n'est trouvée
        """
        # --- Calcul des bornes temporelles ---
        if derniers_jours and not date_debut:
            date_debut = datetime.now(timezone.utc) - timedelta(
                days=derniers_jours
            )
        if not date_fin:
            date_fin = datetime.now(timezone.utc)

        logger.info(
            "Extraction des alertes du %s au %s",
            date_debut.isoformat() if date_debut else "début",
            date_fin.isoformat(),
        )

        # --- Construction et exécution de la requête ---
        requete = self._construire_requete(date_debut, date_fin, filtres)

        documents = []
        compteur = 0

        # Utilisation de l'helper scan() pour itérer sur tous les résultats
        # sans gérer manuellement le scroll_id
        for doc in scan(
            self.es,
            query=requete,
            index=self.es_config["index_pattern"],
            scroll=self.es_config.get("scroll_timeout", "5m"),
            size=self.es_config.get("scroll_size", 1000),
            request_timeout=self.es_config.get("request_timeout", 30),
        ):
            documents.append(self._extraire_champs_document(doc))
            compteur += 1

            # Log de progression tous les 10 000 documents
            if compteur % 10000 == 0:
                logger.info("  %d documents extraits...", compteur)

        if not documents:
            logger.warning("Aucune alerte trouvée pour la plage spécifiée.")
            # Retourner un DataFrame vide avec les bonnes colonnes
            return pd.DataFrame(
                columns=[
                    "timestamp", "src_ip", "dest_ip", "src_port",
                    "dest_port", "protocol", "signature_id",
                    "signature_msg", "priority", "packet_size", "label",
                ]
            )

        logger.info("Extraction terminée — %d alertes récupérées", compteur)
        return pd.DataFrame(documents)

    def calculer_features_derivees(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcule les features dérivées à partir des données brutes.

        Features calculées :
        - Temporelles : heure du jour, jour de la semaine
        - Fréquentielles : nombre d'alertes par IP, par port, taux/minute
        - Réseau : IP privée, sous-réseau, destinations uniques
        - Statistiques : écart entre ports source et destination

        Args:
            df: DataFrame avec les données brutes extraites

        Returns:
            DataFrame enrichi avec les features dérivées
        """
        if df.empty:
            logger.warning("DataFrame vide — aucune feature dérivée à calculer")
            return df

        logger.info("Calcul des features dérivées...")
        df = df.copy()

        # =====================================================================
        # 1. Features temporelles
        # =====================================================================
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        # Heure du jour (0-23) — utile pour détecter les activités nocturnes
        df["hour_of_day"] = df["timestamp"].dt.hour

        # Jour de la semaine (0=lundi, 6=dimanche)
        df["day_of_week"] = df["timestamp"].dt.dayofweek

        # =====================================================================
        # 2. Features de fréquence par IP source
        # =====================================================================
        # Nombre total d'alertes générées par chaque IP source
        freq_src_ip = df["src_ip"].value_counts()
        df["src_ip_frequency"] = df["src_ip"].map(freq_src_ip).fillna(0)

        # =====================================================================
        # 3. Features de fréquence par port destination
        # =====================================================================
        freq_dest_port = df["dest_port"].value_counts()
        df["dest_port_frequency"] = (
            df["dest_port"].map(freq_dest_port).fillna(0)
        )

        # =====================================================================
        # 4. Taux d'alertes par minute pour chaque IP source
        # =====================================================================
        df = self._calculer_taux_alertes(df)

        # =====================================================================
        # 5. Nombre de destinations uniques par IP source
        # =====================================================================
        # Indicateur de scan : une IP source contactant beaucoup de
        # destinations différentes est suspecte
        dest_uniques = df.groupby("src_ip")["dest_ip"].nunique()
        df["unique_dest_count"] = (
            df["src_ip"].map(dest_uniques).fillna(0).astype(int)
        )

        # =====================================================================
        # 6. Indicateur IP privée (RFC 1918)
        # =====================================================================
        # Les alertes venant d'IP privées ont un profil différent
        # (trafic interne vs externe)
        df["is_private_ip"] = df["src_ip"].apply(est_ip_privee).astype(int)

        # =====================================================================
        # 7. Sous-réseau source (/24) — pour réduire la cardinalité
        # =====================================================================
        df["src_subnet"] = df["src_ip"].apply(extraire_subnet)

        # =====================================================================
        # 8. Écart entre ports
        # =====================================================================
        # Un port source éphémère (>1024) vers un port destination bas (<1024)
        # est un pattern classique de connexion client→serveur
        df["src_port"] = pd.to_numeric(df["src_port"], errors="coerce").fillna(0)
        df["dest_port"] = pd.to_numeric(
            df["dest_port"], errors="coerce"
        ).fillna(0)
        df["port_diff"] = abs(df["src_port"] - df["dest_port"])

        logger.info(
            "Features dérivées calculées — %d colonnes au total", len(df.columns)
        )
        return df

    def _calculer_taux_alertes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcule le taux d'alertes par minute pour chaque IP source.

        Le taux est calculé sur l'ensemble de la période d'observation :
        nombre d'alertes / durée en minutes. Cela donne une mesure
        d'intensité d'activité pour chaque IP.

        Args:
            df: DataFrame avec colonnes timestamp et src_ip

        Returns:
            DataFrame avec la colonne alert_rate_per_minute ajoutée
        """
        df = df.copy()

        # Calculer la durée d'observation par IP source
        stats_ip = df.groupby("src_ip").agg(
            nb_alertes=("timestamp", "count"),
            premiere_alerte=("timestamp", "min"),
            derniere_alerte=("timestamp", "max"),
        )

        # Durée en minutes (minimum 1 pour éviter division par zéro)
        stats_ip["duree_minutes"] = (
            (stats_ip["derniere_alerte"] - stats_ip["premiere_alerte"])
            .dt.total_seconds()
            .div(60)
            .clip(lower=1)
        )

        # Taux = nombre d'alertes / durée en minutes
        stats_ip["alert_rate_per_minute"] = (
            stats_ip["nb_alertes"] / stats_ip["duree_minutes"]
        )

        df["alert_rate_per_minute"] = (
            df["src_ip"]
            .map(stats_ip["alert_rate_per_minute"])
            .fillna(0)
            .round(4)
        )

        return df

    def extraire_features(
        self,
        date_debut: Optional[datetime] = None,
        date_fin: Optional[datetime] = None,
        derniers_jours: Optional[int] = None,
        filtres: Optional[Dict[str, Any]] = None,
        sauvegarder: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Pipeline complet d'extraction : données brutes → features dérivées.

        C'est la méthode principale à appeler. Elle enchaîne :
        1. Extraction des données brutes depuis Elasticsearch
        2. Calcul de toutes les features dérivées
        3. Sauvegarde optionnelle en CSV

        Args:
            date_debut: Date de début de la plage
            date_fin: Date de fin de la plage
            derniers_jours: Alternative à date_debut (N derniers jours)
            filtres: Filtres Elasticsearch supplémentaires
            sauvegarder: Chemin du fichier CSV de sortie (optionnel)

        Returns:
            DataFrame complet avec toutes les features

        Example:
            >>> extractor = SnortFeatureExtractor()
            >>> df = extractor.extraire_features(derniers_jours=7)
            >>> df.to_csv("data/training_features.csv", index=False)
        """
        # Étape 1 : Extraction des données brutes
        df = self.extraire_donnees_brutes(
            date_debut=date_debut,
            date_fin=date_fin,
            derniers_jours=derniers_jours,
            filtres=filtres,
        )

        # Étape 2 : Calcul des features dérivées
        df = self.calculer_features_derivees(df)

        # Étape 3 : Sauvegarde optionnelle
        if sauvegarder:
            chemin_sortie = Path(sauvegarder)
            chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(chemin_sortie, index=False)
            logger.info("Features sauvegardées dans %s", chemin_sortie)

        return df

    def extraire_features_alerte_unique(
        self, alerte: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Extrait les features d'une seule alerte (pour l'inférence en temps réel).

        Cette méthode est utilisée par l'API /predict pour transformer
        une alerte brute en features exploitables par le modèle.

        Note : Les features de fréquence (src_ip_frequency, etc.) sont
        calculées sur l'alerte seule et valent donc 1. Pour un scoring
        plus précis, le contexte historique devrait être pris en compte
        (amélioration future).

        Args:
            alerte: Dictionnaire avec les champs bruts de l'alerte Snort

        Returns:
            DataFrame à une ligne avec toutes les features calculées
        """
        # Créer un DataFrame à partir de l'alerte unique
        df = pd.DataFrame([alerte])

        # Appliquer le calcul de features dérivées
        df = self.calculer_features_derivees(df)

        return df


# =============================================================================
# Point d'entrée pour exécution directe
# =============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Extraction de features Snort depuis Elasticsearch"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Chemin vers le fichier de configuration (défaut: config/config.yaml)",
    )
    parser.add_argument(
        "--jours",
        type=int,
        default=7,
        help="Nombre de jours à extraire (défaut: 7)",
    )
    parser.add_argument(
        "--sortie",
        type=str,
        default="data/features_extraites.csv",
        help="Chemin du fichier CSV de sortie",
    )
    args = parser.parse_args()

    # Exécution de l'extraction
    extracteur = SnortFeatureExtractor(args.config)
    df_features = extracteur.extraire_features(
        derniers_jours=args.jours,
        sauvegarder=args.sortie,
    )

    # Affichage du résumé
    print("\n" + "=" * 60)
    print("RÉSUMÉ DE L'EXTRACTION")
    print("=" * 60)
    print(f"  Alertes extraites : {len(df_features)}")
    print(f"  Colonnes          : {len(df_features.columns)}")
    print(f"  Features          : {list(df_features.columns)}")
    if not df_features.empty:
        print(f"\n  Plage temporelle  : "
              f"{df_features['timestamp'].min()} → "
              f"{df_features['timestamp'].max()}")
        print(f"  IP sources uniques: {df_features['src_ip'].nunique()}")
        print(f"  Signatures Snort  : {df_features['signature_id'].nunique()}")
    print("=" * 60)
