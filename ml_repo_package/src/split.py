"""Session-level train/validation/test split.

Reproduces Person 1's split exactly (same calls, same seed) so it can be
checked against splits.parquet. Votes in one session never land in two splits.
"""
import pandas as pd
from sklearn.model_selection import train_test_split


def split_by_session(df, seed=42):
    """Return a table with columns id, evaluation_session_id, split.

    70/15/15 by unique session id. Labels: train, validation, test.
    Row order of df matters (unique() keeps first-seen order), so pass
    clean_en.parquet in its saved order.
    """
    sessions = df["evaluation_session_id"].unique()
    train, hold = train_test_split(sessions, test_size=0.30, random_state=seed)
    val, test = train_test_split(hold, test_size=0.50, random_state=seed)
    label = pd.Series("test", index=sessions)
    label.loc[train] = "train"
    label.loc[val] = "validation"
    out = df[["id", "evaluation_session_id"]].copy()
    out["split"] = out["evaluation_session_id"].map(label).values
    return out.reset_index(drop=True)


def check_split(sp, df):
    """Hard checks. Raises AssertionError on any failure."""
    assert sp["id"].is_unique, "duplicate vote ids in split table"
    assert set(sp["id"]) == set(df["id"]), "split ids differ from data ids"
    assert sp["split"].isin(["train", "validation", "test"]).all(), "bad split label"
    per_session = sp.groupby("evaluation_session_id")["split"].nunique()
    assert per_session.max() == 1, "a session appears in more than one split"
    return {
        "sessions": sp.groupby("split")["evaluation_session_id"].nunique().to_dict(),
        "votes": sp["split"].value_counts().to_dict(),
    }
