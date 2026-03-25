# =====================================================================================
# SCRIPT UNIFIÉ V4.3 : MOTEUR DE RECHERCHE HYBRIDE (MODÈLES LÉGERS POUR LA MÉMOIRE)
# =====================================================================================
# AMÉLIORATIONS DE CETTE VERSION :
#
# 1. MODÈLE WHISPER PLUS LÉGER :
#    - Utilise le modèle "base" au lieu de "medium" pour le chargement initial.
#    - Cela garantit que le script ne plantera pas au démarrage sur les GPU à 15 Go
#      et laisse plus de mémoire libre pour les autres opérations.
# =====================================================================================

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pickle
import random
import gc
import re
from PIL import Image
from tqdm.auto import tqdm
import numpy as np
from collections import defaultdict

# --- Import des bibliothèques nécessaires ---
import whisper
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
from moviepy.editor import VideoFileClip
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from sentence_transformers import SentenceTransformer, util
from IPython.display import display, Video, HTML
from google.colab import userdata
import google.generativeai as genai

# Configuration de l'API Google
try:
    api_key = userdata.get('GOOGLE_API_KEY')
    genai.configure(api_key=api_key)
    print("✅ Clé API chargée avec succès depuis les secrets de Colab.")
except userdata.SecretNotFoundError:
    print("❌ ERREUR : Le secret 'GOOGLE_API_KEY' n'a pas été trouvé.")
except Exception as e:
    print(f"❌ ERREUR lors de la configuration de l'API : {e}")

# Configuration du modèle LLM Gemini
generation_config = {"temperature": 0.1, "top_p": 1, "top_k": 1, "max_output_tokens": 2048}
safety_settings = [{"category": c, "threshold": "BLOCK_MEDIUM_AND_ABOVE"} for c in ["HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT"]]
llm_model = genai.GenerativeModel(model_name="models/gemini-flash-latest", generation_config=generation_config, safety_settings=safety_settings)

def llm_analyze_query_intent(query: str):
    """Utilise un LLM pour analyser la requête de l'utilisateur."""
    prompt = f"""Analyse la requête de recherche vidéo suivante : "{query}"
    Réponds UNIQUEMENT avec un objet JSON valide avec deux clés :
    1. "is_dialogue_query": un booléen (true si la requête est une citation).
    2. "extracted_dialogue": la phrase à rechercher, ou null."""
    try:
        response = llm_model.generate_content(prompt)
        json_response_text = response.text.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(json_response_text)
    except Exception as e:
        print(f"Erreur LLM : {e}")
        return {"is_dialogue_query": False, "extracted_dialogue": None}
# NOUVELLE FONCTION POUR LA PONDÉRATION PAR LE LLM
def llm_get_modality_weights(query: str):
    """
    Utilise le LLM pour déterminer les poids des modalités (visuel, description, transcription)
    en fonction de l'intention sémantique de la requête.
    """
    prompt = f"""
    Analyse la requête de recherche vidéo suivante : "{query}"
    Ton objectif est de déterminer l'importance relative de trois types d'informations pour trouver le meilleur résultat :
    1.  **Visuel** : L'apparence des objets, des personnes, des lieux (couleurs, formes, actions visibles).
    2.  **Description (Caption)** : Une description textuelle générale de ce qui se passe dans la scène.
    3.  **Transcription** : Les dialogues ou les sons spécifiques transcrits.

    Réponds UNIQUEMENT avec un objet JSON valide contenant trois clés : "visual_weight", "caption_weight", et "transcription_weight".
    - La somme des trois poids doit être égale à 1.0.
    - Si la requête est très visuelle (ex: "montre-moi une voiture rouge"), le poids visuel doit être élevé.
    - Si la requête est une description de scène (ex: "la scène où ils sont sur un bateau"), le poids de la description doit être élevé.
    - Si la requête concerne ce que quelqu'un dit (ex: "quand il dit 'je suis le roi du monde'"), le poids de la transcription doit être élevé.
    - Si la requête est ambiguë, répartis les poids de manière équilibrée.

    Exemple pour la requête "montre la scène avec la voiture de sport bleue":
    {{
      "visual_weight": 0.7,
      "caption_weight": 0.2,
      "transcription_weight": 0.1
    }}
    """
    try:
        response = llm_model.generate_content(prompt)
        json_response_text = response.text.strip().replace("```json", "").replace("```", "").strip()
        weights = json.loads(json_response_text)

        # Vérification et normalisation pour s'assurer que la somme est 1.0
        total = sum(weights.values())
        if total == 0: return 0.34, 0.33, 0.33 # Fallback

        return (
            weights.get("visual_weight", 0) / total,
            weights.get("caption_weight", 0) / total,
            weights.get("transcription_weight", 0) / total,
        )
    except Exception as e:
        print(f"⚠️ Erreur lors de la récupération des poids du LLM : {e}. Utilisation des poids par défaut.")
        # En cas d'échec, on retourne des poids équilibrés
        return 0.34, 0.33, 0.33
# =====================================================================================
# SECTION 1 : MODÈLES DE RÉSEAUX DE NEURONES ET D'ANALYSE
# =====================================================================================
class AttentionAggregator(nn.Module):
    def __init__(self, embedding_dim):
        super(AttentionAggregator, self).__init__()
        self.attention_net = nn.Sequential(nn.Linear(embedding_dim, embedding_dim // 2), nn.Tanh(), nn.Linear(embedding_dim // 2, 1))
    def forward(self, scene_embeddings):
        attn_scores = self.attention_net(scene_embeddings)
        attn_weights = F.softmax(attn_scores.squeeze(-1), dim=0)
        global_vector = torch.sum(scene_embeddings * attn_weights.unsqueeze(-1), dim=0)
        return global_vector, attn_weights

class QueryIntentAnalyzer:
    """
    Cette classe utilise désormais un LLM pour déterminer dynamiquement les poids
    des modalités en fonction de la requête de l'utilisateur.
    """
    def __init__(self):
        # Les listes de mots-clés ne sont plus nécessaires pour la pondération principale,
        # mais peuvent être conservées pour une logique de secours si besoin.
        print("🧠 L'analyseur d'intention utilise maintenant le LLM pour la pondération.")

    def get_weights(self, query: str):
        """
        Interroge le LLM pour obtenir les poids des modalités.
        """
        print(f"-> Analyse de la requête '{query}' par le LLM pour la pondération...")
        weights = llm_get_modality_weights(query)
        print(f"-> Poids déterminés par le LLM : Visuel={weights[0]:.2f}, Description={weights[1]:.2f}, Transcription={weights[2]:.2f}")
        return weights
# =====================================================================================
# SECTION 2 : FONCTIONS DU PIPELINE DE TRAITEMENT
# =====================================================================================
def run_scene_analysis_and_embedding(config):
    """Orchestre toutes les étapes de traitement des vidéos."""
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    print("--- DÉBUT PHASE 1 : TRAITEMENT DES DONNÉES ---")

    # Étape 0 : Transcription complète (avec Whisper)
    print("Chargement de Whisper pour la transcription complète...")

    # ##########################################################################
    # ## MODIFICATION CRUCIALE POUR LA MÉMOIRE (N°2) ##
    # ##########################################################################
    # Le modèle "medium" est encore trop grand. "base" est beaucoup plus léger.
    whisper_model = whisper.load_model("base", device=config['device'])

    video_files = [f for f in os.listdir(config['VIDEO_DIR']) if f.lower().endswith((".mp4", ".avi", ".mov"))]
    for video_file in tqdm(video_files, desc="Transcription complète des vidéos"):
        video_path = os.path.join(config['VIDEO_DIR'], video_file)
        transcript_path = os.path.join(config['TRANSCRIPTS_DIR'], f"{os.path.splitext(video_file)[0]}.json")
        if not os.path.exists(transcript_path):
            result = whisper_model.transcribe(video_path, fp16=(config['device']=='cuda'), word_timestamps=True)
            with open(transcript_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

    del whisper_model
    gc.collect()
    torch.cuda.empty_cache()
    print("Mémoire de Whisper libérée.")

    if not os.path.exists(config['SCENE_DATA_JSON_PATH']) or os.path.getsize(config['SCENE_DATA_JSON_PATH']) == 0:
        print("Lancement de l'analyse multi-images des scènes...")

        # Étape 1 : Analyse des scènes (avec BLIP-2 léger)
        print("Chargement de BLIP-2 pour la description d'images...")
        model_name = "Salesforce/blip2-flan-t5-xl"
        blip_processor = Blip2Processor.from_pretrained(model_name)
        blip_model = Blip2ForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.float16
        ).to(config['device'])
        print(f"Modèle {model_name} chargé.")

        all_scene_data = []
        for video_file in tqdm(video_files, desc="Analyse Vidéos"):
            video_path = os.path.join(config['VIDEO_DIR'], video_file)
            video_basename = os.path.splitext(video_file)[0]
            try:
                video = open_video(video_path)
                scene_manager = SceneManager()
                scene_manager.add_detector(ContentDetector(threshold=27.0))
                scene_manager.detect_scenes(video=video, show_progress=False)
                scenes = scene_manager.get_scene_list()
                if not scenes: scenes = [(video.base_timecode, video.duration)]

                for i, (start, end) in enumerate(tqdm(scenes, desc=f"Scènes de {video_file}", leave=False)):
                    start_sec, end_sec = start.get_seconds(), end.get_seconds()
                    scene_image_paths, scene_captions = [], []

                    with VideoFileClip(video_path).subclip(start_sec, end_sec) as clip:
                        if clip.duration is None or clip.duration < 0.5: continue

                        for t in np.arange(0, clip.duration, config['FRAME_EXTRACTION_INTERVAL']):
                            frame_img = Image.fromarray(clip.get_frame(t)).convert("RGB")
                            image_path = os.path.join(config['IMAGES_DIR'], f"{video_basename}_scene_{i}_frame_{int(t)}.jpg")
                            frame_img.save(image_path)

                            with torch.no_grad():
                                prompt = "A detailed description of the scene is:"
                                inputs = blip_processor(images=frame_img, text=prompt, return_tensors="pt").to(config['device'], torch.float16)
                                output = blip_model.generate(**inputs, max_new_tokens=75)
                                caption = blip_processor.decode(output[0], skip_special_tokens=True).strip()

                            scene_image_paths.append(image_path)
                            scene_captions.append(caption)
                            del inputs, output
                            gc.collect(); torch.cuda.empty_cache()

                        if not scene_image_paths: continue

                        all_scene_data.append({
                            "video_file": video_file, "scene_index": i,
                            "start_seconds": start_sec, "end_seconds": end_sec,
                            "image_paths": scene_image_paths, "image_captions": scene_captions,
                            "transcription": ""
                        })
            except Exception:
                import traceback
                print(f"--- ERREUR DÉTAILLÉE SUR {video_file} ---"); traceback.print_exc()

            gc.collect(); torch.cuda.empty_cache()

        with open(config['SCENE_DATA_JSON_PATH'], 'w', encoding='utf-8') as f: json.dump(all_scene_data, f, indent=4)

        del blip_processor, blip_model
        gc.collect(); torch.cuda.empty_cache()
        print("Mémoire de BLIP-2 libérée.")

    if not os.path.exists(config['SCENE_EMBEDDINGS_PATH']):
        print("Création des embeddings multiples par scène...")
        with open(config['SCENE_DATA_JSON_PATH'], 'r', encoding='utf-8') as f: scene_data = json.load(f)
        embedding_model = SentenceTransformer('clip-ViT-B-32', device=config['device'])

        scene_embeddings_data = {}
        for video_file in tqdm(list(set(s['video_file'] for s in scene_data)), desc="Création Embeddings Vidéos"):
            scene_embeddings_data[video_file] = {}
            scenes_for_video = [s for s in scene_data if s['video_file'] == video_file]

            for scene in scenes_for_video:
                scene_idx = scene['scene_index']
                try:
                    images = [Image.open(p) for p in scene['image_paths']]
                    if not images: continue
                    visual_embeds = embedding_model.encode(images, convert_to_tensor=True, device=config['device'])
                    caption_embeds = embedding_model.encode(scene['image_captions'], convert_to_tensor=True, device=config['device'])
                    transcription_embed = embedding_model.encode(scene['transcription'], convert_to_tensor=True, device=config['device'])
                    scene_embeddings_data[video_file][scene_idx] = {
                        'visual_embeddings': visual_embeds.cpu(), 'caption_embeddings': caption_embeds.cpu(),
                        'transcription_embeddings': transcription_embed.cpu()
                    }
                except Exception as e: print(f"Erreur embedding scène {scene_idx} de {video_file}: {e}")
        with open(config['SCENE_EMBEDDINGS_PATH'], 'wb') as f: pickle.dump(scene_embeddings_data, f)

    if not os.path.exists(config['FINAL_VECTORS_PATH']):
        print("Lancement de l'entraînement des AttentionAggregators...")
        with open(config['SCENE_EMBEDDINGS_PATH'], 'rb') as f: scene_embeddings_data = pickle.load(f)

        training_data = {}
        for video_file, scenes in scene_embeddings_data.items():
            if not scenes: continue
            training_data[video_file] = {
                'visual_embeddings': torch.stack([s['visual_embeddings'].mean(dim=0) for s in scenes.values() if s['visual_embeddings'].nelement() > 0]).to(config['device']),
                'caption_embeddings': torch.stack([s['caption_embeddings'].mean(dim=0) for s in scenes.values() if s['caption_embeddings'].nelement() > 0]).to(config['device']),
                'transcription_embeddings': torch.stack([s['transcription_embeddings'] for s in scenes.values()]).to(config['device'])
            }

        video_names = list(training_data.keys())
        if len(video_names) < 2:
            print("ERREUR: Pas assez de vidéos pour l'entraînement."); return
        embedding_dim = training_data[video_names[0]]['visual_embeddings'].shape[1]
        visual_agg, caption_agg, trans_agg = [AttentionAggregator(embedding_dim).to(config['device']) for _ in range(3)]
        params = list(visual_agg.parameters()) + list(caption_agg.parameters()) + list(trans_agg.parameters())
        optimizer = optim.Adam(params, lr=config['LEARNING_RATE'])
        loss_fn = nn.CosineEmbeddingLoss()

        for epoch in range(config['NUM_EPOCHS']):
            progress_bar = tqdm(range(0, len(video_names), config['BATCH_SIZE']), desc=f"Epoch {epoch+1}/{config['NUM_EPOCHS']}")
            for i in progress_bar:
                batch_names = video_names[i:i+config['BATCH_SIZE']];
                if len(batch_names) < 2: continue
                optimizer.zero_grad()
                v_globals = [visual_agg(training_data[name]['visual_embeddings'])[0] for name in batch_names]
                c_globals = [caption_agg(training_data[name]['caption_embeddings'])[0] for name in batch_names]
                t_globals = [trans_agg(training_data[name]['transcription_embeddings'])[0] for name in batch_names]
                v_vecs, c_vecs, t_vecs = torch.stack(v_globals), torch.stack(c_globals), torch.stack(t_globals)
                loss = sum([
                    loss_fn(t_vecs, v_vecs, torch.ones(len(batch_names)).to(config['device'])),
                    loss_fn(t_vecs, c_vecs, torch.ones(len(batch_names)).to(config['device'])),
                    loss_fn(t_vecs, torch.roll(v_vecs, 1, 0), -torch.ones(len(batch_names)).to(config['device'])),
                    loss_fn(t_vecs, torch.roll(c_vecs, 1, 0), -torch.ones(len(batch_names)).to(config['device']))
                ])
                loss.backward(); optimizer.step()
                progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        print("Génération des vecteurs finaux...")
        final_video_vectors = {}
        with torch.no_grad():
            for name, data in training_data.items():
                v_vec, _ = visual_agg(data['visual_embeddings'])
                c_vec, _ = caption_agg(data['caption_embeddings'])
                t_vec, _ = trans_agg(data['transcription_embeddings'])
                final_video_vectors[name] = {
                    "global_visual_vector": v_vec.cpu().numpy(), "global_caption_vector": c_vec.cpu().numpy(),
                    "global_transcription_vector": t_vec.cpu().numpy()
                }
        with open(config['FINAL_VECTORS_PATH'], 'wb') as f: pickle.dump(final_video_vectors, f)
    print("--- PHASE 1 TERMINÉE ---")

# =====================================================================================
# SECTION 3 & 4 : MOTEUR DE RECHERCHE ET ORCHESTRATEUR
# =====================================================================================
class VideoSearchEngine:
    def __init__(self, config):
        self.config, self.device = config, config['device']
        print("\n--- Chargement du Moteur de Recherche de SCÈNES (Multi-Images) ---")
        self.embedding_model = SentenceTransformer('clip-ViT-B-32', device=self.device)
        self.intent_analyzer = QueryIntentAnalyzer()
        with open(config['FINAL_VECTORS_PATH'], 'rb') as f: self.global_vectors = pickle.load(f)
        with open(config['SCENE_EMBEDDINGS_PATH'], 'rb') as f: self.scene_embeddings = pickle.load(f)
        with open(config['SCENE_DATA_JSON_PATH'], 'r', encoding='utf-8') as f: self.scene_metadata = json.load(f)
        self.metadata_lookup = defaultdict(dict)
        for scene in self.scene_metadata: self.metadata_lookup[scene['video_file']][scene['scene_index']] = scene
        self.video_names = list(self.global_vectors.keys())
        print("Moteur de recherche de SCÈNES prêt.")

    def search(self, query: str, top_k_coarse=10, top_k_final=5):
        w_v, w_c, w_t = self.intent_analyzer.get_weights(query)
        query_vector = self.embedding_model.encode(query, convert_to_tensor=True, device=self.device)

        coarse_scores = []
        for name in self.video_names:
            gv = self.global_vectors[name]
            sim_v = F.cosine_similarity(query_vector, torch.tensor(gv['global_visual_vector']).to(self.device), dim=0)
            sim_c = F.cosine_similarity(query_vector, torch.tensor(gv['global_caption_vector']).to(self.device), dim=0)
            sim_t = F.cosine_similarity(query_vector, torch.tensor(gv['global_transcription_vector']).to(self.device), dim=0)
            coarse_scores.append((name, (w_v * sim_v) + (w_c * sim_c) + (w_t * sim_t)))

        candidate_videos = [name for name, score in sorted(coarse_scores, key=lambda x: x[1], reverse=True)[:top_k_coarse]]

        final_results = []
        for video_name in candidate_videos:
            if video_name not in self.scene_embeddings: continue
            for scene_idx, segments in self.scene_embeddings[video_name].items():
                if not segments or segments['visual_embeddings'].nelement() == 0: continue
                v_embeds = segments['visual_embeddings'].to(self.device)
                c_embeds = segments['caption_embeddings'].to(self.device)
                t_embed = segments['transcription_embeddings'].to(self.device)
                sim_v = util.pytorch_cos_sim(query_vector, v_embeds).mean()
                sim_c = util.pytorch_cos_sim(query_vector, c_embeds).mean()
                sim_t = util.pytorch_cos_sim(query_vector, t_embed).mean()
                segment_score = (w_v * sim_v) + (w_c * sim_c) + (w_t * sim_t)
                scene_info = self.metadata_lookup[video_name].get(scene_idx)
                if scene_info: final_results.append({"video": video_name, "best_score": segment_score.item(), **scene_info})
        return sorted(final_results, key=lambda x: x['best_score'], reverse=True)[:top_k_final]

def find_dialogue_clip(query, transcripts_data, dialogue_model, device):
    best_match = {"score": -1.0}
    query_embedding = dialogue_model.encode(query, convert_to_tensor=True, device=device)
    for video_file, data in tqdm(transcripts_data.items(), desc=f"Recherche dialogue"):
        all_words = [word for segment in data.get('segments', []) for word in segment.get('words', [])]
        if not all_words: continue
        for i in range(len(all_words) - len(query.split()) + 1):
            window = all_words[i : i + len(query.split())]
            text = " ".join([w['word'].strip() for w in window])
            sim = util.pytorch_cos_sim(query_embedding, dialogue_model.encode(text, convert_to_tensor=True, device=device))[0][0]
            if sim > best_match["score"]:
                best_match = {"score": sim.item(), "video_file": video_file, "start_time": window[0]['start'], "end_time": window[-1]['end'], "text": text}
                if sim >= 0.999: return best_match
    return best_match

def display_results(result, config, is_dialogue=False):
    if is_dialogue:
        print(f"\n--- Résultat de DIALOGUE (Score: {result['score']:.2f}) ---")
        print(f"🗣️ \"{result['text']}\"")
        video_path = os.path.join(config['VIDEO_DIR'], result['video_file'])
        start, end = result['start_time'], result['end_time']
    else:
        print(f"\n[ RÉSULTAT DE SCÈNE (Score: {result['best_score']:.4f}) ]")
        video_path = os.path.join(config['VIDEO_DIR'], result['video_file'])
        start, end = result['start_seconds'], result['end_seconds']
        captions = result.get('image_captions', [])
        if captions:
            # Note: Pour simplifier, on affiche la première caption. Le calcul de la meilleure se fait dans la recherche.
            print(f"  Meilleure Desc.: {captions[0]}")

    print(f"🎬 {os.path.basename(video_path)} | 🕒 {start:.2f}s - {end:.2f}s")
    temp_clip_path = os.path.join(config['ANALYSIS_RESULTS_DIR'], "temp_clip.mp4")
    try:
        with VideoFileClip(video_path).subclip(start, end) as clip:
            clip.write_videofile(temp_clip_path, codec="libx264", audio_codec="aac", logger=None, verbose=False)
        display(Video(temp_clip_path, embed=True, width=500))
    except Exception as e:
        display(HTML(f"<p style='color:red;'>Erreur d'affichage : {e}</p>"))
    finally:
        if os.path.exists(temp_clip_path): os.remove(temp_clip_path)

def smart_search_orchestrator(query, config, scene_search_engine, dialogue_data, dialogue_model):
    print(f"\n====================\nRecherche pour : '{query}'\n====================")
    llm_analysis = llm_analyze_query_intent(query)

    if llm_analysis.get('is_dialogue_query') and llm_analysis.get('extracted_dialogue'):
        dialogue_result = find_dialogue_clip(llm_analysis['extracted_dialogue'], dialogue_data, dialogue_model, config['device'])
        if dialogue_result['score'] >= 0.80:
            display_results(dialogue_result, config, is_dialogue=True)
            return

    scene_results = scene_search_engine.search(query)
    if not scene_results:
        print("Aucun résultat de scène trouvé.")
        return
    for res in scene_results:
        display_results(res, config, is_dialogue=False)

if __name__ == '__main__':
    config = {
        "VIDEO_DIR": '/content/videos_leonardo_dicaprio',
        "ANALYSIS_RESULTS_DIR": '/content/scene_analysis_data_v4_final',
        "device": 'cuda' if torch.cuda.is_available() else 'cpu',
        "NUM_EPOCHS": 50, "BATCH_SIZE": 2, "LEARNING_RATE": 1e-4,
        "FRAME_EXTRACTION_INTERVAL": 4.0
    }
    config.update({
        "IMAGES_DIR": os.path.join(config['ANALYSIS_RESULTS_DIR'], 'scene_images'),
        "TRANSCRIPTS_DIR": os.path.join(config['ANALYSIS_RESULTS_DIR'], 'full_transcripts'),
        "SCENE_DATA_JSON_PATH": os.path.join(config['ANALYSIS_RESULTS_DIR'], 'rich_scene_data_multi_image.json'),
        "SCENE_EMBEDDINGS_PATH": os.path.join(config['ANALYSIS_RESULTS_DIR'], 'scene_embeddings_multi_image.pkl'),
        "FINAL_VECTORS_PATH": os.path.join(config['ANALYSIS_RESULTS_DIR'], 'final_global_vectors_multi_image.pkl')
    })

    for path in [config['VIDEO_DIR'], config['ANALYSIS_RESULTS_DIR'], config['IMAGES_DIR'], config['TRANSCRIPTS_DIR']]:
        os.makedirs(path, exist_ok=True)

    if not any(f.lower().endswith((".mp4", ".avi", ".mov")) for f in os.listdir(config['VIDEO_DIR'])):
        print(f"ERREUR: Aucun fichier vidéo trouvé dans '{config['VIDEO_DIR']}'.")
    else:
        run_scene_analysis_and_embedding(config)
        if not os.path.exists(config['FINAL_VECTORS_PATH']):
             print("ERREUR: Le traitement initial n'a pas pu être complété.")
        else:
            scene_search_engine = VideoSearchEngine(config)
            dialogue_embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=config['device'])
            dialogue_data = {}
            for file in os.listdir(config['TRANSCRIPTS_DIR']):
                if file.endswith(".json"):
                    match = next((vf for vf in scene_search_engine.video_names if vf.startswith(os.path.splitext(file)[0])), None)
                    if match:
                        with open(os.path.join(config['TRANSCRIPTS_DIR'], file), 'r', encoding='utf-8') as f:
                            dialogue_data[match] = json.load(f)

            print(f"\n=======================================================\n           MOTEUR DE RECHERCHE HYBRIDE PRÊT\n=======================================================")
            while True:
                try:
                    query = input("\nEntrez votre recherche (scène ou dialogue) ou 'quit' pour sortir : ")
                    if query.lower() in ['quit', 'exit']: break
                    smart_search_orchestrator(query, config, scene_search_engine, dialogue_data, dialogue_embedding_model)
                except (KeyboardInterrupt, EOFError): break
            print("Au revoir !")
