# video-search-engine
# 🎬 Moteur de Recherche Vidéo Hybride

Un moteur de recherche vidéo multimodal qui permet de retrouver des scènes
ou des dialogues dans des vidéos à partir d'une requête en langage naturel.

## 🧠 Comment ça fonctionne

Le moteur combine 3 modalités pour trouver la scène la plus pertinente :
- **Visuel** : embeddings d'images avec CLIP
- **Description** : légendes de scènes générées par BLIP-2
- **Transcription** : reconnaissance vocale avec Whisper

Un **LLM Gemini** pondère dynamiquement les 3 modalités selon l'intention de ta requête.

## 🏗️ Architecture
```
Requête
   ↓
Gemini (analyse d'intention)
   ↓
   ├─── Requête VISUELLE/SCÈNE ──────────────────────────────────┐
   │         ↓                                                    │
   │    Poids dynamiques (visuel / description / transcription)   │
   │         ↓                                                    │
   │    Embeddings CLIP (scènes)                                  │
   │         ↓                                                    │
   │    AttentionAggregator (PyTorch)                             │
   │         ↓                                                    │
   │    Top-K scènes classées ───────────────────────────────────►│
   │                                                              │
   └─── Requête DIALOGUE ────────────────────────────────────────┐│
             ↓                                                    ││
        Extraction du dialogue (Gemini)                           ││
             ↓                                                    ││
        Recherche par fenêtre glissante (all-MiniLM-L6-v2)        ││
             ↓                                                    ││
        Meilleur segment audio ──────────────────────────────────►││
                                                                  ↓↓
                                                         Résultat + clip vidéo
```

## 🚀 Installation
```bash
pip install -r requirements.txt
```

## ▶️ Utilisation

1. Ajoute tes vidéos dans le dossier `videos/`
2. Ajoute ta clé API Google (Gemini) dans les secrets Google Colab sous le nom `GOOGLE_API_KEY`
3. Lance le script :
```bash
python video_search_engine.py
```

4. Tape ta requête (scène ou dialogue) :
```
> montre-moi la scène où ils sont sur un bateau
> quand il dit "je suis le roi du monde"
```

## 🛠️ Modèles utilisés

| Modèle | Rôle |
|---|---|
| `openai/whisper-base` | Transcription audio |
| `Salesforce/blip2-flan-t5-xl` | Description des scènes |
| `clip-ViT-B-32` | Embeddings visuels et textuels |
| `gemini-flash-latest` | Analyse d'intention de la requête |
| `all-MiniLM-L6-v2` | Recherche de dialogues |

## ⚙️ Prérequis

- Python 3.8+
- GPU recommandé (CUDA)
- Google Colab ou environnement local
