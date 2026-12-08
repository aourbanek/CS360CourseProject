import pandas as pd
import re

# Dataset importing and basic cleanup
df = pd.read_csv("rotten_tomatoes_movies.csv")
df = df.drop(columns=["rating","ratingContents","releaseDateTheaters","releaseDateStreaming","runtimeMinutes",
                      "originalLanguage","director","writer","boxOffice","distributor","soundMix"])
df = df[(df["audienceScore"] >= 0) & (df["tomatoMeter"] >= 0)] # Only keeps rows with an audienceScore and tomatoMeter value

# Cleaning up genre column to only keep first genre (if there are multiple to begin with) assuming the first genre is the most prominent
df['genre'] = df['genre'].str.replace("[,&]", " ", regex=True) # Converts any commas & ampersands in genre lists to spaces
df['genre'] = df['genre'].str.split(" ")                       # Splits genre string into individual words (and extra spaces)
df['genre'] = df['genre'].str[0].astype(str)                   # Only keeps first genre and resets type to str instead of "object"

# The central question for each row: is the audience score greater than the critic score?
df['audienceGreater'] = (df['audienceScore'] > df['tomatoMeter'])

# COMMENT OUT IN FINAL // Test outputs to verify successful cleanup
print(df.head())
print(df.columns.tolist())