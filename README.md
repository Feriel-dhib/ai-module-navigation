# Ma3ak AI Backend

Backend Flask pour accessibilite mobile (STT, TTS, gestes air-click, adaptation UI).

## Lancement

- Host par defaut: `0.0.0.0`
- Port par defaut: `5001` (configurable via variable d'environnement `PORT`)

Depuis le dossier parent de `ai_module`:

```bash
PORT=5001 python3 -m ai_module.api.app
```

### Cle API (production / serveur externe)

Pour exposer l'API sur Internet et limiter l'acces aux clients autorises (Flutter, autres appareils), definis une cle secrete sur le serveur :

```bash
export MA3AK_API_KEY="$(openssl rand -hex 32)"
PORT=5001 python3 -m ai_module.api.app
```

(`API_KEY` est aussi accepte comme alias.)

- Si **aucune** cle n'est definie : comportement developpeur inchangé, **pas** de verification.
- Si une cle est definie : **toutes** les routes exigent l'en-tete `X-API-Key: <cle>` **ou** `Authorization: Bearer <cle>`, sauf `GET /health` (pour probes / supervision).

La reponse `GET /health` inclut `api_key_required` (`true` / `false`) pour que le client sache s'il doit envoyer une cle.

**Flutter** : ajouter la meme valeur (idealement via `--dart-define` ou fichier env non commite) sur chaque requete HTTP, par exemple avec `dio` :

```dart
final dio = Dio(BaseOptions(
  baseUrl: 'https://ton-serveur.example.com',
  headers: {'X-API-Key': const String.fromEnvironment('MA3AK_API_KEY')},
));
```

Les cles dans une application mobile ne sont pas invisibles (reverse engineering) ; pour une securite forte par utilisateur, completer avec login / JWT plus tard.

## Deploiement sur Render (serveur toujours accessible)

Guide pas a pas : [docs/DEPLOY_RENDER.md](docs/DEPLOY_RENDER.md) (`Dockerfile`, `render.yaml` a la racine).

## Modele Whisper

Le backend valide l'integrite du modele `base.pt` (SHA256) au demarrage.

Si le modele est absent ou corrompu, lance:

```bash
python3 -m ai_module.scripts.download_whisper
```

Ce script telecharge `base.pt` avec retry et verification SHA256.

## API

- `GET /health` : etat du service + readiness des composants (`api_key_required`, pas de cle requise pour cet endpoint)
- `POST /stt` : transcription audio via Whisper (langues acceptées uniquement : **français, arabe, anglais** ; sinon réponse `400`)
- `POST /tts` : synthese vocale via pyttsx3 (serveur)
- `POST /air-click` : detection gestuelle
- `POST /adapt` : mode UI selon handicap

## Note importante sur /tts

`/tts` utilise `pyttsx3` cote serveur et ne renvoie pas de flux audio au mobile.
Il declenche la lecture audio sur la machine serveur.
