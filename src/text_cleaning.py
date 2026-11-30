"""Text cleaning for the financial sentiment data.

Deliberately conservative. The rules here come out of what 01_data_inspection.ipynb
actually found in the raw CSVs:

  URLs      -> replaced with the token URL   (~47% of rows; a t.co link carries no sentiment)
  @handles  -> replaced with the token USER  (~3% of rows)
  $TICKERS  -> preserved, they are the subject of the sentence
  #hashtags -> the '#' is dropped, the word is kept
  emoji     -> preserved
  mojibake  -> repaired with ftfy
  punctuation -> preserved, including curly quotes

No stopword removal, no stemming, no lowercasing. The downstream vectoriser can
decide about case; throwing it away here would be irreversible.
"""

from __future__ import annotations

import re

import ftfy

# ftfy's default config also "uncurls" quotes, turning ' into '. That rewrites 636
# rows that were never broken, so we turn it off and keep punctuation as-authored.
# What is left is genuine mojibake repair: 32 rows in train, e.g.
#   'ItaÃƒÂº Unibanco' -> 'Itau Unibanco' (with the real accent)
#   'Mini&trade;'      -> 'Mini(tm)'      (with the real symbol)
#   'w...â€¦'          -> 'w...…'
_FTFY_CONFIG = ftfy.TextFixerConfig(uncurl_quotes=False)

# U+009D is an undefined C1 byte and U+FFFD is the replacement character. Both are
# the residue of an encoding round trip that destroyed the original character, so
# ftfy cannot recover them - there is nothing left to decode. 28 occurrences of
# U+009D survive ftfy, always directly after the punctuation it replaced
# ("trillion-\x9dand", "reality'\x9d"), so dropping it leaves readable text.
_UNRECOVERABLE = re.compile(r"[\u009d�]")

_URL = re.compile(r"https?://\S+|www\.\S+")
_HANDLE = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_WHITESPACE = re.compile(r"\s+")

URL_TOKEN = "URL"
USER_TOKEN = "USER"

# A row is 'truncated' when the source tweet hit the character limit. The ellipsis
# sits BEFORE the trailing URL, not at the end of the string, so this must not be
# anchored with $ - anchoring it reports 0.1% instead of the real 18%.
_TRUNCATION = re.compile(r"…|\.\.\.")


def clean_text(text: str) -> str:
    """Apply the cleaning rules to one string."""
    text = ftfy.fix_text(text, config=_FTFY_CONFIG)
    text = _UNRECOVERABLE.sub("", text)

    # URLs before handles: a URL can contain '@' and we do not want it to become USER.
    text = _URL.sub(URL_TOKEN, text)
    text = _HANDLE.sub(USER_TOKEN, text)
    text = _HASHTAG.sub(r"\1", text)

    # NBSP (U+00A0, 144 of them) collapses to a normal space here.
    return _WHITESPACE.sub(" ", text).strip()


def add_clean_columns(df, text_col: str = "text"):
    """Return a copy of ``df`` with ``text_clean`` and ``is_truncated`` added.

    The original ``text`` column is left untouched.
    """
    out = df.copy()
    out["text_clean"] = out[text_col].map(clean_text)
    out["is_truncated"] = out[text_col].str.contains(_TRUNCATION, regex=True)
    return out
