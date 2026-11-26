# Gouvernance des données : licence, limites, pilotes et secrets


## 1. Source et licence (OpenF1)
- **Source :** l'API [OpenF1](https://openf1.org). Les données historiques (à partir de 2023) sont gratuites et ne demandent aucune authentification. Les données en temps réel nécessitent un abonnement payant.
- **Statut :** OpenF1 se présente comme un projet open source non officiel, sans lien avec les sociétés de la Formule 1. Toutes les marques liées à la F1 appartiennent à Formula One Licensing B.V.
- **Licence :** le site et le README d'OpenF1 ne nomment aucune licence de données et n'indiquent aucune restriction d'usage. Nous gardons donc un usage prudent : **pédagogique et non commercial** (projet Jedha AI Fullstack), avec la source citée. Notre script de téléchargement (`src/pitwall/ingestion/download_openf1.py`) documente la même hypothèse.
- **Aucune affiliation :** Pit Wall AI n'a aucun lien avec la Formule 1, la FIA ou une écurie. Le nom « Pit Wall » et les termes F1 servent uniquement à décrire le sujet.
- **À revérifier en cas de changement de contexte :** si le projet devient public ou commercial, il faudra d'abord revérifier la licence et les conditions d'OpenF1 et des détenteurs des droits de la F1.

## 2. Limites des données
- **Limite de requêtes :** notre script attend entre deux requêtes pour rester sous 30 requêtes par minute (hypothèse du palier gratuit, écrite dans le script).
- **Historique uniquement :** l'API gratuite sert des sessions passées. Le MVP **rejoue donc des courses passées** (backtest walk-forward) ; il n'utilise pas de données en direct. Le GP de Las Vegas est mis de côté de l'entraînement et sert de course d'inférence pour la démo.
- **Problèmes connus, traités dans le Silver** (détails dans `docs/silver_process.md`) :
  - `pit.json` incohérent dans certaines courses (Australie 2026) : arrêts manquants retrouvés à partir de `laps.json`.
  - Fenêtres de Safety Car sans message de fin, drapeaux rouges annoncés seulement par un message texte.
  - Quelques valeurs manquantes (par exemple un `date_start` vide à Las Vegas 2026).
- **Les données brutes ne sont jamais modifiées :** le Bronze garde les JSON tels que téléchargés. Chaque règle de nettoyage est dans le code, testée (`tests/test_silver.py`) et listée dans `quality_report_<year>.csv`.

## 3. Données des pilotes
Ce sont des données sportives publiques (tours, relais, arrêts aux stands, état de la piste, météo, positions).
La couche Silver (lap_state) identifie un pilote uniquement par son driver_number. Aucun nom de pilote n'est stocké dans le Silver ni le Gold, donc le modèle ne voit jamais de noms. Les noms sont ajoutés seulement pour l'affichage dans l'application Streamlit finale, à partir des données publiques drivers d'OpenF1 (une correspondance driver_number → nom, faite au moment de l'affichage).
La radio d'équipe est réduite à un booléen, team_radio (« le pilote a eu au moins un message pendant ce tour »). Aucun audio ni aucune transcription n'est stocké.
Le modèle prédit un arrêt aux stands dans les 2 prochains tours à partir de l'état de la course. C'est un outil d'aide à la décision stratégique : il ne profile, ne classe et n'évalue aucune personne.

## 4. RGPD et éthique
Est-ce une donnée personnelle ? Un driver_number désigne une personne réelle (une personnalité publique) dès qu'on le croise avec des sources publiques. Nous traitons donc ces données comme des données personnelles au sens du RGPD, même si ce sont des données sportives publiques.

Minimisation : nous ne gardons que ce dont le modèle a besoin. Dans les couches de données : pas de nom, pas de date de naissance, pas de nationalité, pas de coordonnées, pas d'audio ni de transcription de la radio, seulement le driver_number, pseudonyme. Les noms n'apparaissent que dans la démo Streamlit, pour la lisibilité. Ce sont des informations publiques (la liste officielle des engagés), affichées telles que dans OpenF1, et elles ne sont pas stockées dans nos jeux de données.

Pas de données sensibles : rien sur la santé, les opinions ou la vie privée. Uniquement des données de performance d'un événement sportif public.

Finalité : projet pédagogique, aide à la décision stratégique (prédiction d'arrêt aux stands). Les données ne servent pas à profiler, classer, évaluer ou prendre des décisions sur une personne.

Source : les données viennent de l'API publique OpenF1. Nous ne collectons aucune source privée et aucune donnée directement auprès des personnes.

Conservation et partage : les données restent dans un bucket S3 privé et sur les machines de l'équipe. Elles ne sont pas partagées hors de l'équipe. Elles peuvent être supprimées à la fin du projet.

Si le périmètre change : un usage public ou commercial demanderait une base légale, une information des personnes et une revue par une personne qualifiée. Cette page est un document de projet, pas un avis juridique.

## 5. Secrets
- **Ne jamais** commiter une clé AWS, un mot de passe, un token ou un fichier `.env`, et ne jamais en coller dans un notebook, une capture d'écran ou un chat.
- L'accès AWS passe par une session de connexion (`aws login`, profil `pitwall`). Les identifiants restent sur la machine du développeur ; `docker-compose.yml` monte seulement le dossier local `~/.aws` dans le conteneur.
- Seuls des réglages non secrets apparaissent dans le dépôt (nom du bucket `pitwall-ai-data`, nom du profil).
- Les fichiers de données ne sont pas versionnés : ils vivent dans S3 et dans un dossier local `data/` hors de Git.
- Le dépôt GitHub est **privé**. Les adresses e-mail des auteurs dans `pyproject.toml` devraient être remplacées par des adresses « no-reply » GitHub avant toute publication.
- Si un secret est commité par erreur : le révoquer immédiatement (changer la clé), puis nettoyer l'historique. Supprimer le fichier ne suffit pas.

## Sources
- [Documentation OpenF1](https://openf1.org/docs) : statut non officiel, données historiques gratuites depuis 2023, temps réel payant.
- [README OpenF1 (GitHub)](https://github.com/br-g/openf1) : avertissement et mention des marques.
