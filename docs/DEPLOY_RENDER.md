# Déployer Ma3ak AI sur Render (étape par étape)

Ce guide suppose que ton code est sur **GitHub** (ou GitLab / Bitbucket connecté à Render).

## Avant de commencer

- **Compte** : [render.com](https://render.com) — inscription gratuite.
- **Limites** : Whisper + PyTorch + MediaPipe sont **lourds**. Le plan **gratuit** peut échouer au build (timeout, RAM) ou être très lent. En pratique, un plan **payant** avec au moins **2 Go RAM** est plus fiable.

### Si Render envoie « exceeded its memory limit » (OOM)

Le **plan gratuit** (~512 Mo RAM) est souvent **trop petit** : au premier `/stt`, Whisper charge le modèle en RAM ; `/eye-navigation` charge MediaPipe Face Mesh. Un pic ou deux requêtes peut faire redémarrer le service.

**Actions recommandées :**

1. **Monter l’instance** sur Render (au moins **1 Go**, idéal **2 Go**) pour ce service — c’est la solution la plus fiable.
2. Vérifier les **logs** au moment du crash (pics de trafic, uploads volumineux).
3. Côté client Flutter : éviter d’envoyer **beaucoup de requêtes en parallèle** vers `/stt` et `/eye-navigation`.
4. Après déploiement du Dockerfile à jour : **1 worker, 1 thread** Gunicorn (réduit un peu la mémoire vs 2 threads).

---

## Étape 1 — Pousser le projet sur Git

Depuis ton Mac, dans le dossier du projet :

```bash
cd /chemin/vers/ai_module
git init
git add .
git commit -m "Prepare Render deployment"
```

Crée un dépôt vide sur GitHub, puis :

```bash
git remote add origin https://github.com/TON_USER/TON_REPO.git
git branch -M main
git push -u origin main
```

---

## Étape 2 — Créer le service sur Render

1. Va sur [dashboard.render.com](https://dashboard.render.com).
2. Clique **New +** → **Web Service**.
3. Connecte ton compte **GitHub** (ou autre) et choisis le **dépôt**.
4. Configure :
   - **Name** : par ex. `ma3ak-ai-backend`
   - **Region** : proche de tes utilisateurs (ex. Frankfurt).
   - **Branch** : `main`
   - **Runtime** : **Docker**
   - **Dockerfile path** : `Dockerfile`
   - **Docker build context directory** : `.` (racine du repo)

---

## Étape 3 — Variables d’environnement

Dans la section **Environment** du service :

| Clé | Valeur |
|-----|--------|
| `MA3AK_API_KEY` | Une longue chaîne secrète (ex. `openssl rand -hex 32`). **La même** valeur sera utilisée dans Flutter (`X-API-Key`). |
| `FLASK_DEBUG` | `false` (déjà défini dans le Dockerfile ; tu peux le fixer ici aussi). |

Render injecte automatiquement **`PORT`** — ne pas le remplacer.

Clique **Create Web Service**. Le **premier déploiement** peut prendre **15–30 minutes** (téléchargement PyTorch, build).

---

## Étape 4 — Vérifier que ça tourne

Quand le déploiement est **Live**, note l’URL du type :

`https://ma3ak-ai-backend.onrender.com`

Dans un navigateur ou avec curl :

```bash
curl https://TON_SERVICE.onrender.com/health
```

Tu dois voir du JSON avec `"status": "ok"` et `"api_key_required": true` si `MA3AK_API_KEY` est définie.

Tester une route protégée :

```bash
curl -X POST https://TON_SERVICE.onrender.com/adapt \
  -H "Content-Type: application/json" \
  -H "X-API-Key: TA_CLE_SECRETE" \
  -d '{"user_type":"blind"}'
```

Réponse attendue : `{"mode":"voice_mode"}`.

---

## Étape 5 — Flutter

- **Base URL** : `https://TON_SERVICE.onrender.com` (sans slash final, ou selon ton client HTTP).
- **En-tête** : `X-API-Key: <MA3AK_API_KEY>` sur toutes les requêtes sauf si tu n’appelles que `/health` sans clé.

Ne commite **pas** la clé dans le code ; utilise `--dart-define`, `flutter_secure_storage`, ou des fichiers locaux ignorés par Git.

---

## Plan gratuit Render : mise en veille

Sur le plan gratuit, le service **s’endort** après une période sans trafic. Le **premier** appel après réveil peut prendre **plus d’une minute** ou expirer. Pour une app sérieuse, prévois un **plan payant** ou un **cron** externe qui ping `/health` (limité : ça ne garantit pas que le modèle Whisper soit déjà chargé).

---

## Dépannage

| Problème | Piste |
|----------|--------|
| Build failed / out of memory | Passer à une instance avec plus de RAM ou un plan supérieur. |
| Build timeout | Rebuild ; ou contact Render pour limites ; ou image pré-construite sur Docker Hub. |
| 401 sur les routes | Vérifier `MA3AK_API_KEY` et l’en-tête `X-API-Key` côté client. |
| 503 Whisper | Réseau ou checksum modèle ; logs Render → **Logs**. |
| `/tts` ne fait rien d’audible | Normal sur un serveur Linux sans audio ; la synthèse est prévue pour la machine serveur. |

---

## Fichiers utiles dans ce repo

- `Dockerfile` — image de production (Gunicorn, ffmpeg, dépendances).
- `render.yaml` — blueprint optionnel pour recréer le service.
- `.dockerignore` — réduit la taille du contexte de build.
