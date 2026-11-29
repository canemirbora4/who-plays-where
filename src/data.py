"""Loading, cleaning and splitting the EA Sports FC 25 player data."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_raw() -> pd.DataFrame:
    """Male + female files stacked, with a Gender column (all_players.csv has none)."""
    male = pd.read_csv(C.DATA_RAW / "male_players.csv").assign(Gender="Male")
    female = pd.read_csv(C.DATA_RAW / "female_players.csv").assign(Gender="Female")
    df = pd.concat([male, female], ignore_index=True)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def _parse_cm(s: pd.Series) -> pd.Series:   # "182cm / 6'0\"" -> 182
    return s.str.extract(r"(\d+)\s*cm", expand=False).astype(int)


def _parse_kg(s: pd.Series) -> pd.Series:   # "75kg / 165lb" -> 75
    return s.str.extract(r"(\d+)\s*kg", expand=False).astype(int)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop goalkeepers, parse text columns, keep the columns we use."""
    df = raw[raw["Position"] != "GK"].copy()
    df = df.rename(columns={"Weak foot": "Weak Foot", "Skill moves": "Skill Moves",
                            "play style": "PlayStyles"})
    df["Height"] = _parse_cm(df["Height"])
    df["Weight"] = _parse_kg(df["Weight"])
    df["Left Footed"] = (df["Preferred foot"] == "Left").astype(int)
    df["Alternative positions"] = df["Alternative positions"].fillna("")
    df["Line"] = df["Position"].map(C.LINE_OF)

    assert set(df["Position"]) == set(C.POSITIONS), set(df["Position"])
    assert df[C.FEATURES].notna().all().all()
    assert df["url"].is_unique

    df = df.reset_index(drop=True)
    df.insert(0, "pid", np.arange(len(df)))
    keep = (["pid", "Name", "Gender", "Position", "Line", "OVR"] + C.FEATURES
            + ["Alternative positions", "PlayStyles", "Nation", "League", "Team", "url"])
    return df[keep]


def build_clean() -> pd.DataFrame:
    C.DATA_PROC.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw())
    df.to_csv(C.CLEAN_CSV, index=False)
    return df


def load_clean() -> pd.DataFrame:
    return pd.read_csv(C.CLEAN_CSV, keep_default_na=False,
                       na_values={c: [""] for c in ["OVR"] + C.FEATURES})


def make_split(df: pd.DataFrame) -> dict:
    """One fixed stratified 80/20 split (by position x gender), saved to disk."""
    strata = df["Position"] + "_" + df["Gender"]
    tr, te = train_test_split(df["pid"].to_numpy(), test_size=C.TEST_SIZE,
                              stratify=strata, random_state=C.SEED, shuffle=True)
    split = {"seed": C.SEED, "test_size": C.TEST_SIZE,
             "train": sorted(int(i) for i in tr), "test": sorted(int(i) for i in te)}
    C.SPLIT_JSON.write_text(json.dumps(split))
    return split


def load_split() -> dict:
    return json.loads(C.SPLIT_JSON.read_text())


def train_test(features=None):
    """Return (X_train, X_test, y_train, y_test, df_train, df_test) for the fixed split.

    y is the integer index of the position in C.POSITIONS.
    """
    features = features or C.FEATURES
    df = load_clean().set_index("pid")
    split = load_split()
    d_tr, d_te = df.loc[split["train"]], df.loc[split["test"]]
    enc = {p: i for i, p in enumerate(C.POSITIONS)}
    return (d_tr[features].to_numpy(float), d_te[features].to_numpy(float),
            d_tr["Position"].map(enc).to_numpy(), d_te["Position"].map(enc).to_numpy(),
            d_tr, d_te)
