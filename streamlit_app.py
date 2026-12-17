"""
Milestone 3 - Partie 3 : Application Streamlit (tableau de bord xG en direct)

Lancer l'application à partir de la racine du dépôt (le service Flask de la
partie 2B doit déjà rouler) :

    uv run streamlit run streamlit_app.py

Sources :
- st.text_input : https://docs.streamlit.io/develop/api-reference/widgets/st.text_input
- st.button : https://docs.streamlit.io/develop/api-reference/widgets/st.button
- st.session_state : https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state
- st.sidebar : https://docs.streamlit.io/develop/api-reference/layout/st.sidebar
- st.columns : https://docs.streamlit.io/develop/api-reference/layout/st.columns
- st.metric : https://docs.streamlit.io/develop/api-reference/data/st.metric
- st.dataframe : https://docs.streamlit.io/develop/api-reference/data/st.dataframe
- st.success / st.error : https://docs.streamlit.io/develop/api-reference/status/st.success
  https://docs.streamlit.io/develop/api-reference/status/st.error
- dict.clear : https://docs.python.org/fr/3/library/stdtypes.html#dict.clear
- st.subheader / st.text : https://docs.streamlit.io/develop/api-reference/text/st.subheader
  https://docs.streamlit.io/develop/api-reference/text/st.text
"""

import os

import streamlit as st

from ift6758.data.milestone3_Q1_game_client import GameClient
from ift6758.flask_client.serving_client import ServingClient

# Adresse du service de prédiction (partie 2B), lue dans l'environnement
SERVING_IP = os.environ.get("SERVING_IP", "127.0.0.1")
SERVING_PORT = int(os.environ.get("SERVING_PORT", "5000"))

# Streamlit relance tout le script à chaque clic : on garde les deux clients
# dans st.session_state pour ne pas perdre la liste des événements déjà traités
if "game_client" not in st.session_state:
    st.session_state.game_client = GameClient()
if "serving_client" not in st.session_state:
    st.session_state.serving_client = ServingClient(ip=SERVING_IP, port=SERVING_PORT)

game_client = st.session_state.game_client
serving_client = st.session_state.serving_client

st.title("Hockey Visualization App")

# For TAs : 
# Models available in the Wandb registry (workspace IFT6758-2026-B07).
# In the Model textbox, enter q3-logistic-regression, q5-xgboost or q6-models.
# In the Version textbox, enter the version number or its alias:
# - for q3-logistic-regression :
#    - v0 or distance
#    - v1 or angle
#    - v2 or distance_angle or latest
# - for q5-xgboost :
#    - v0 or all-features-tuned or latest
# - for q6-models :
#    - v2 or kmeans (not loading properly)
#    - v3 or decision-tree
#    - v4 or mlp or latest (not loading properly)
#
# Only the q3-logistic-regression models are used for the predictions shown in the app
# since they only need the distance and angle_abs features.

# Barre latérale : choix du modèle à télécharger du registre Wandb
with st.sidebar:
    workspace = st.text_input("Workspace", value="IFT6758-2026-B07")
    model = st.text_input("Model", value="q3-logistic-regression")
    version = st.text_input("Version", value="distance")

    if st.button("Get model"):
        response = serving_client.download_registry_model(workspace, model, version)
        if response.get("loaded"):
            # Nouveau modèle : on oublie les matchs déjà suivis pour que le prochain
            # « Ping game » recalcule tous les tirs avec ce modèle
            game_client.games.clear()
            st.success(f"Modèle chargé : {response['current_model']}")
        else:
            st.error(f"Échec du téléchargement. Modèle actuel : {response.get('current_model')}")

# Page principale : choix du match
game_id = st.text_input("Game ID", value="2021020329")

if st.button("Ping game"):
    if game_client.get_game(game_id) is None:
        st.error(f"Match {game_id} introuvable")
    else:
        # Seuls les nouveaux tirs sont envoyés au service de prédiction
        game_client.ping_game(game_id, prediction_model=serving_client.predict)

# Affichage du match (s'il a déjà été interrogé au moins une fois)
if game_id in game_client.games:
    game = game_client.games[game_id]
    info = game.game_info
    home, away = info["home"], info["away"]

    st.subheader(f"Game {game_id}: {home} vs {away}")
    st.text(f"Period {info['current_period']} - {info['time_left']} left")

    # Somme des buts espérés par équipe, comparée au score réel
    xg = game.expected_goals()
    home_xg = xg.get(home, 0.0)
    away_xg = xg.get(away, 0.0)

    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            label=f"{home} xG (actual)",
            value=f"{home_xg:.1f} ({info['home_score']})",
            delta=f"{home_xg - info['home_score']:.1f}",
        )
    with col2:
        st.metric(
            label=f"{away} xG (actual)",
            value=f"{away_xg:.1f} ({info['away_score']})",
            delta=f"{away_xg - info['away_score']:.1f}",
        )

    # Toutes les caractéristiques, avec la probabilité de but du modèle
    st.subheader("Data used for predictions (and predictions)")
    st.dataframe(game.shots)
