import pandas as pd
from src.data.cleaning import clean_data


def test_cleaning_keeps_same_track_in_different_genres():
    row = {"genre":"Pop", "artist_name":"A", "track_name":"Song", "track_id":"id1", "popularity":70,
           "duration_ms":180000, "acousticness":0.2, "danceability":0.5, "energy":0.7,
           "instrumentalness":0.0, "liveness":0.1, "loudness":-5.0, "speechiness":0.05, "tempo":120.0, "valence":0.6}
    df = pd.DataFrame([row, {**row, "genre":"Rock"}])
    cleaned = clean_data(df)
    assert len(cleaned) == 2
    assert cleaned["track_id"].nunique() == 1
    assert set(cleaned["popularity_class"]) == {1}
