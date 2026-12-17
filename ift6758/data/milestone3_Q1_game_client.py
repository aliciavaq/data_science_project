
"""
Milestone 3 task 1: live game client.

Downloads the play-by-play of live/historical NHL games and only adds new events not already porcessed before
"""

import logging
from dataclasses import  field
import numpy as np
import pandas as pd
import requests

from ift6758.data.question_3 import add_shot_geometry, fill_missing_attacked_net,get_attacked_net, get_empty_net


logger = logging.getLogger(__name__)

SHOT_TYPES = {"shot-on-goal", "goal"}
GAME_STATES={"OFF","LIVE","FUT"}

class Game:
    """
    stores current state and shot data for one game 
    
    """
    def __init__(self, game_id):
        self.game_id = str(game_id)
        self.game_state = ""             
        self.processed = set()    
        self.game_info = {}             
        self.shots = pd.DataFrame()     


    def reset(self):
        # Clears the stored data 

        self.game_state = ""
        self.processed = set()
        self.game_info = {}
        self.shots =pd.DataFrame()

    def expected_goals(self):
        # adds the predicted goal probabilities for both teams
        if "goal_prob" not in self.shots:
            return {}
        team_xg = self.shots.groupby("team")["goal_prob"].sum()
        return team_xg.to_dict()
        

class GameClient:
    #keeps tracks of multiple Game objects
    def __init__(self,timeout=10):
        self.timeout=timeout
        self.games={}

    def get_game(self, game_id):
            game_id = str(game_id)
            if game_id in self.games:
                return self.games[game_id]
            # Check first if game exists 
            try:
                response = requests.get(
                    f"https://api-web.nhle.com/v1/meta/game/{game_id}",
                    timeout=self.timeout)
                response.raise_for_status()
            except requests.exceptions.RequestException as e:
                logger.warning(f"Could not retrieve game {game_id}: {e}")
                return None

            self.games[game_id] = Game(game_id)
            return self.games[game_id]

    def fetch_plays(self,game_id):
        # Get the latest play-by-play data using NHL API.
        response = requests.get(f"https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play",
                                timeout=self.timeout)      
        response.raise_for_status()
        return response.json()
    
    def ping_game(self, game_id, prediction_model=None):

        # Processes previously unseen events.New shot data is added to current game
        
        game = self.get_game(game_id)
        # Finished game object is static. No need to ping again
        if game.game_state == "OFF":
            logger.info(f"No new shots.Game {game.game_id} has already ended and been processed")
            return pd.DataFrame()

        game_data= self.fetch_plays(game.game_id)
        game.game_state = game_data.get("gameState","")
        game.game_info = self.update_game(game_data)

        # exclude already processed events.
        new_plays = []
        for p in game_data.get("plays",[]):
            event_id = p.get("eventId")
            if event_id not in game.processed:
                new_plays.append(p)
                game.processed.add(event_id)


        home_id  =game_data["homeTeam"]["id"]
        away_id =game_data["awayTeam"]["id"]
        teams = {home_id: game_data["homeTeam"]["abbrev"],
                  away_id: game_data["awayTeam"]["abbrev"]
                  }
        
        rows = []
        for play in new_plays:
            period_type=play.get("periodDescriptor",{}).get("periodType") 
            if (play.get("typeDescKey") in SHOT_TYPES) and(period_type != "SO"):
                shot = self._shot_row(play,game.game_id, game_data["homeTeam"],game_data["awayTeam"])
                rows.append(shot)
        new_shots = pd.DataFrame(rows)
        if len(new_shots) >0:
            new_shots = add_shot_geometry(fill_missing_attacked_net(new_shots) )          
            new_shots["angle_abs"] = new_shots["angle"].abs()
            new_shots["is_empty_net"] = new_shots["is_empty_net"].fillna(0).astype(int)  
            new_shots = new_shots.dropna(subset=["distance", "angle_abs"])

        if prediction_model is not None and len(new_shots) > 0:
            new_shots["goal_prob"] = prediction_model(new_shots)   

        game.shots = pd.concat([game.shots,new_shots], ignore_index=True)
        logger.info(
                    f"Game {game.game_id} ({game.game_state}): "
                    f"{len(new_plays)} new events ({len(new_shots)} new shots) "
                    f"{len(game.shots)} total shots"
                )
        return new_shots

    @staticmethod
    #  same as milestone 2 code for shot data columns
    def _shot_row(play, game_id, home_team, away_team):

        home_team_id = home_team.get("id")
        away_team_id = away_team.get("id")
        event_type = play.get("typeDescKey")
        details = play.get("details", {})
        period_info = play.get("periodDescriptor",{})

        team_id = details.get("eventOwnerTeamId")

        team_name = None
        if team_id is not None and team_id == home_team_id:
            team_name = home_team.get("abbrev")
        elif team_id is not None and team_id == away_team_id:
            team_name = away_team.get("abbrev")

        situation_code = play.get("situationCode")
        is_empty_net = get_empty_net(situation_code, team_id,home_team_id, away_team_id)

        home_defending_side = play.get("homeTeamDefendingSide")
        net_x = get_attacked_net(home_defending_side, team_id,home_team_id, away_team_id)

        return {
            "game_id": game_id,
            "event_id": play.get("eventId"),
            "period": period_info.get("number"),
            "time": play.get("timeInPeriod"),
            "team": team_name,
            "is_home": int(team_id == home_team_id),
            "is_goal": int(event_type == "goal"),
            "x": details.get("xCoord"),
            "y": details.get("yCoord"),
            "net_x": net_x,
            "is_empty_net": is_empty_net,
        }

    @staticmethod
    def update_game(game_data):
        # Gets current score and game clock.
        home = game_data.get("homeTeam", {})
        away = game_data.get("awayTeam", {})
        return {
            "home":home.get("abbrev"),
            "away":away.get("abbrev"),
            "home_score":home.get("score", 0),
            "away_score":away.get("score", 0),
            "current_period": game_data.get("periodDescriptor", {}).get("number"),
            "time_left": game_data.get("clock", {}).get("timeRemaining"),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    client = GameClient()
    # Check for historical game
    """ game_id = 2024020333   
    #dummy model.
    stub =lambda df: np.random.uniform(0,1, len(df))  
    ping1 = client.ping_game(game_id, prediction_model=stub)
    ping2 = client.ping_game(game_id, prediction_model=stub)   
    game = client.get_game(game_id)

    print("New shots, 1st ping:", len(ping1), "-- 2nd ping:", len(ping2))
    print(game.game_state, game.game_info)
    print(game.expected_goals())
    print(game.shots.head())
 """


        










