# IDS ML — Module de Classification pour SOC

Système de détection d'intrusion basé sur Machine Learning, conçu pour s'intégrer
à une architecture SOC existante (pfSense → Snort IDS → ELK Stack → n8n SOAR).

## Architecture

```
pfSense → Snort IDS → Logstash → Elasticsearch 7.17
                                        ↓
                              API ML (FastAPI :8000)
                                        ↓
                              n8n SOAR (webhook)
                                  ↓           ↓
                           VirusTotal       MISP
                                  ↓
                           Score de risque
```

Le module ML s'insère **avant** le scoring de risque dans n8n pour :
- Filtrer les faux positifs (réduction du bruit d'alertes)
- Scorer chaque alerte avec une probabilité de vrai positif
- Prioriser le traitement humain sur les alertes à haute confiance

## État Actuel

Le système a été implémenté et entraîné avec succès sur le dataset **NSL-KDD**.

**Performances du modèle (Random Forest) :**
- **Accuracy** : 99.59%
- **F1-Score** : 99.59%
- **AUC-ROC** : 99.98%
- **Validation croisée (5-fold)** : 99.59% (±0.04%)

**Top 5 Features utilisées :**
1. `packet_size` (39.5%)
2. `src_ip_frequency` (14.0%)
3. `alert_rate_per_minute` (10.8%)
4. `dest_port` (10.5%)
5. `signature_id_freq` (8.2%)

Le modèle sérialisé est sauvegardé dans `models/` et l'API FastAPI est actuellement **en cours d'exécution** sur `http://localhost:8000`.

## Installation

### Prérequis
- Python 3.9+
- Elasticsearch 7.17.x accessible
- n8n configuré avec webhook Snort

### Installation des dépendances

```bash
cd /chemin/vers/snor
pip install -r requirements.txt

# Optionnel : installer XGBoost pour de meilleures performances
pip install xgboost>=1.7.0
```

## Utilisation

### 1. Entraînement initial (dataset public)

```bash
# Avec NSL-KDD
python -m src.training --dataset data/KDDTrain+.txt --type nsl_kdd

# Avec CICIDS2017
python -m src.training --dataset data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv --type cicids2017

# Avec XGBoost
python -m src.training --dataset data/KDDTrain+.txt --type nsl_kdd --algorithme xgboost
```

Le modèle et le pipeline sont sauvegardés dans `models/`.

### 2. Extraction de features depuis Elasticsearch

```bash
# Extraire les 7 derniers jours
python -m src.feature_extraction --jours 7 --sortie data/features_extraites.csv
```

### 3. Lancement de l'API

```bash
# Production
uvicorn src.api:app --host 0.0.0.0 --port 8000

# Développement (rechargement automatique)
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

L'API est accessible sur `http://localhost:8000` avec documentation
Swagger sur `/docs`.

### 4. Test de l'API

```bash
# Health check
curl http://localhost:8000/health

# Prédiction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "src_ip": "192.168.1.105",
    "dest_ip": "203.0.113.50",
    "src_port": 54321,
    "dest_port": 443,
    "protocol": "TCP",
    "signature_id": "1:2024897:1",
    "signature_msg": "ET SCAN Potential SSH Scan",
    "priority": 2,
    "packet_size": 1460
  }'

# Réentraînement (protégé par clé API)
curl -X POST "http://localhost:8000/retrain?derniers_jours=30" \
  -H "X-API-Key: changeme-ids-ml-secret-key"
```

### 5. Intégration n8n

Voir `n8n/n8n_http_request.json` pour l'exemple complet de nœud HTTP Request.

Dans votre workflow n8n :
1. Après le webhook Snort, ajoutez un nœud **HTTP Request** vers `POST /predict`
2. Mappez les champs de l'alerte vers le body JSON attendu
3. Utilisez un nœud **Switch** pour router selon `classification` :
   - `true_positive` + confiance `high` → enrichissement VirusTotal/MISP
   - `true_positive` + confiance `medium` → file d'attente de revue
   - `false_positive` → log et suppression

## Structure du projet

```
snor/
├── config/
│   └── config.yaml              # Configuration centralisée
├── src/
│   ├── __init__.py
│   ├── feature_extraction.py    # Extraction features depuis ES
│   ├── preprocessing.py         # Pipeline préprocessing scikit-learn
│   ├── training.py              # Entraînement et réentraînement
│   └── api.py                   # API FastAPI
├── models/                      # Modèles sérialisés (.joblib)
├── data/                        # Datasets
├── n8n/
│   └── n8n_http_request.json    # Exemple intégration n8n
├── requirements.txt
└── README.md
```

## Configuration

Toute la configuration est centralisée dans `config/config.yaml` :

- **elasticsearch** : Connexion, index pattern, scroll
- **field_mapping** : Mapping des champs Snort dans ES
- **model** : Algorithme, hyperparamètres
- **api** : Port, clé API, seuils de confiance
- **retrain** : Fenêtre de réentraînement

## Réentraînement périodique

### Via cron (recommandé)

```bash
# Réentraînement chaque dimanche à 2h du matin
0 2 * * 0 cd /chemin/vers/snor && python -c "
from src.training import EntraneurModele
e = EntraneurModele('config/config.yaml')
e.reentrainer(derniers_jours=30)
"
```

### Via l'API

```bash
curl -X POST "http://localhost:8000/retrain?derniers_jours=30" \
  -H "X-API-Key: changeme-ids-ml-secret-key"
```

### Via n8n (Schedule Trigger)

Configurez un nœud Schedule Trigger dans n8n pour appeler `/retrain`
périodiquement.

## Sécurité

> ⚠️ **En production, assurez-vous de** :
> - Changer la clé API dans `config.yaml`
> - Activer HTTPS (reverse proxy nginx)
> - Restreindre l'accès réseau à l'API (firewall)
> - Activer l'authentification ES si ce n'est pas déjà fait

## Licence

Usage interne SOC.
